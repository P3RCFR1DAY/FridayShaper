#include <juce_audio_utils/juce_audio_utils.h>
using namespace juce;
using APVTS = AudioProcessorValueTreeState;
struct Knob { const char* id; const char* name; float lo, hi, def; };
static const Knob knobs[] = { {"vpitch","Voice Pitch",-12,12,0}, {"layer","Dry Layer",0,1,0},
    {"drive","Drive",0,1,0}, {"amount","Shape Amount",0,1,1}, {"mix","Mix",0,1,1} };
static const StringArray loops {"1/2 beat","1 beat","2 beats","1 bar","2 bars"}, dirt {"Tape","Tube","Hard Clip","Foldback","Bitcrush"};
static const float loopBeats[] = {0.5f, 1, 2, 4, 8};
static APVTS::ParameterLayout layout() {
    APVTS::ParameterLayout l;
    for (auto& k : knobs) l.add(std::make_unique<AudioParameterFloat>(ParameterID{k.id,1}, k.name, k.lo, k.hi, k.def));
    l.add(std::make_unique<AudioParameterChoice>(ParameterID{"loop",1}, "Loop", loops, 1));
    l.add(std::make_unique<AudioParameterChoice>(ParameterID{"type",1}, "Dirt", dirt, 0));
    return l;
}
static constexpr int LANES = 5, PTS = 32;
static const float flat[LANES] = {1, 1, 0.5f, 0.5f, 0};

struct Shifter {
    std::vector<float> buf; int w = 0; float d = 0, len = 1;
    void prepare(double sr) { buf.assign((size_t)(sr * 0.1), 0.f); len = (float)(sr * 0.035); w = 0; d = 0; }
    float read(float back) const {
        int n = (int)buf.size(); float p = (float)w - back - 1.f; while (p < 0) p += (float)n;
        int i = (int)p; float f = p - (float)i;
        return buf[(size_t)(i % n)] * (1 - f) + buf[(size_t)((i + 1) % n)] * f;
    }
    float process(float x, float ratio) {
        buf[(size_t)w] = x;
        d += 1.f - ratio; while (d >= len) d -= len; while (d < 0) d += len;
        float g = std::sin(MathConstants<float>::pi * d / len); g *= g;
        float y = read(d) * g + read(std::fmod(d + len * 0.5f, len)) * (1 - g);
        w = (w + 1) % (int)buf.size(); return y;
    }
};

class FridayShaper : public AudioProcessor {
    AudioBuffer<float> ring; int w = 0; double sr = 44100, freeBeat = 0; Shifter sh[2]; float lp[2] = {}, sm[LANES] = {};
public:
    APVTS state{*this, nullptr, "state", layout()};
    std::atomic<float> curve[LANES][PTS]; std::atomic<float> head{0};
    float get(const char* id) const { return state.getRawParameterValue(id)->load(); }
    FridayShaper() : AudioProcessor(BusesProperties().withInput("In", AudioChannelSet::stereo()).withOutput("Out", AudioChannelSet::stereo())) {
        for (int l = 0; l < LANES; ++l) for (auto& p : curve[l]) p = flat[l];
    }
    bool isBusesLayoutSupported(const BusesLayout& l) const override {
        return l.getMainInputChannelSet() == AudioChannelSet::stereo() && l.getMainOutputChannelSet() == AudioChannelSet::stereo();
    }
    void prepareToPlay(double s, int) override {
        sr = s; ring.setSize(2, (int)(s * 16)); ring.clear(); w = 0; sh[0].prepare(s); sh[1].prepare(s);
        for (int l = 0; l < LANES; ++l) sm[l] = flat[l];
    }
    void releaseResources() override {}
    void processBlock(AudioBuffer<float>& b, MidiBuffer&) override {
        ScopedNoDenormals nd;
        double bpm = 140, ppq = freeBeat; bool playing = false;
        if (auto* ph = getPlayHead()) if (auto pos = ph->getPosition()) {
            if (auto x = pos->getBpm()) bpm = jmax(40.0, *x);
            playing = pos->getIsPlaying();
            if (playing) if (auto x = pos->getPpqPosition()) ppq = *x;
        }
        double step = bpm / 60.0 / sr, span = loopBeats[(int)get("loop")];
        float vp = get("vpitch"), layer = get("layer"), drive = get("drive"), amt = get("amount"), mix = get("mix");
        int type = (int)get("type"), size = ring.getNumSamples();
        for (int i = 0; i < b.getNumSamples(); ++i) {
            double ph = std::fmod(jmax(0.0, ppq + i * step), span) / span;
            double at = ph * PTS; int a = (int)at % PTS, c = (a + 1) % PTS; float f = (float)(at - std::floor(at));
            for (int l = 0; l < LANES; ++l) {
                float t = curve[l][a] * (1 - f) + curve[l][c] * f;
                sm[l] += ((flat[l] + (t - flat[l]) * amt) - sm[l]) * 0.008f;
            }
            float semis = vp + (sm[2] - 0.5f) * 24.f;
            double back = jmin((double)size - 2, sm[4] * span * 60.0 / bpm * sr);
            float cut = 80.f * std::pow(250.f, sm[1]);
            float co = 1.f - std::exp(-MathConstants<float>::twoPi * jmin(cut, (float)sr * 0.45f) / (float)sr);
            for (int ch = 0; ch < 2; ++ch) {
                float in = b.getSample(ch, i); ring.setSample(ch, w, in);
                double p = w - back; if (p < 0) p += size;
                int r = (int)p; float rf = (float)(p - r);
                float v = ring.getSample(ch, r % size) * (1 - rf) + ring.getSample(ch, (r + 1) % size) * rf;
                float moved = sh[ch].process(v, std::pow(2.f, semis / 12.f));
                if (std::abs(semis) > 0.05f) v = moved + v * layer;
                if (drive > 0) {
                    float x = v * (1 + drive * 14), y;
                    if (type == 0) y = std::tanh(x);
                    else if (type == 1) y = std::tanh(x + 0.35f) - std::tanh(0.35f);
                    else if (type == 2) y = jlimit(-0.8f, 0.8f, x);
                    else if (type == 3) y = std::sin(x * 1.5f);
                    else { float q = std::pow(2.f, 10.f - 8.f * drive); y = std::round(v * q) / q; }
                    v += (y * (1 - drive * 0.35f) - v) * jmin(1.f, drive * 3);
                }
                lp[ch] += co * (v - lp[ch]); if (sm[1] < 0.995f) v = lp[ch];
                float pan = ch == 0 ? jmin(1.f, 2 - 2 * sm[3]) : jmin(1.f, 2 * sm[3]);
                v *= sm[0] * pan;
                b.setSample(ch, i, in + (v - in) * mix);
            }
            w = (w + 1) % size; head = (float)ph;
        }
        freeBeat = ppq + b.getNumSamples() * step;
    }
    AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }
    const String getName() const override { return "FridayShaper"; }
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    double getTailLengthSeconds() const override { return 0; }
    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram(int) override {}
    const String getProgramName(int) override { return {}; }
    void changeProgramName(int, const String&) override {}
    void getStateInformation(MemoryBlock& d) override {
        auto tree = state.copyState();
        for (int l = 0; l < LANES; ++l) { StringArray v; for (auto& p : curve[l]) v.add(String(p.load(), 3)); tree.setProperty("lane" + String(l), v.joinIntoString(","), nullptr); }
        if (auto x = tree.createXml()) copyXmlToBinary(*x, d);
    }
    void setStateInformation(const void* d, int s) override {
        if (auto x = getXmlFromBinary(d, s)) {
            auto tree = ValueTree::fromXml(*x);
            for (int l = 0; l < LANES; ++l) {
                auto v = StringArray::fromTokens(tree.getProperty("lane" + String(l)).toString(), ",", "");
                if (v.size() == PTS) for (int i = 0; i < PTS; ++i) curve[l][i] = v[i].getFloatValue();
            }
            state.replaceState(tree);
        }
    }
};

static const Colour cyan(0xff5ff6ff), pink(0xffff5ad6), lime(0xffd9ff5a), navy(0xff0a0628);

struct StarLook : LookAndFeel_V4 {
    StarLook() {
        setColour(Slider::textBoxTextColourId, cyan); setColour(Slider::textBoxOutlineColourId, Colours::transparentBlack);
        setColour(ComboBox::textColourId, cyan); setColour(PopupMenu::backgroundColourId, navy);
        setColour(PopupMenu::highlightedBackgroundColourId, Colour(0xff5b2a9d));
    }
    void drawRotarySlider(Graphics& g, int x, int y, int w, int h, float pos, float a0, float a1, Slider&) override {
        auto c = Rectangle<int>(x, y, w, h).toFloat().getCentre();
        float r = (float)jmin(w, h) * 0.5f - 3, ang = a0 + pos * (a1 - a0), body = r - 8;
        Path track, arc;
        track.addCentredArc(c.x, c.y, r - 2, r - 2, 0, a0, a1, true);
        arc.addCentredArc(c.x, c.y, r - 2, r - 2, 0, a0, ang, true);
        g.setColour(Colour(0xff241a55)); g.strokePath(track, PathStrokeType(4));
        g.setColour(pink.withAlpha(0.22f)); g.strokePath(arc, PathStrokeType(10));
        g.setGradientFill(ColourGradient(cyan, c.x - r, c.y, pink, c.x + r, c.y, false)); g.strokePath(arc, PathStrokeType(4));
        g.setColour(Colours::black.withAlpha(0.6f)); g.fillEllipse(c.x - body, c.y - body + 3, body * 2, body * 2);
        g.setGradientFill(ColourGradient(Colour(0xfff4f0ff), c.x - body, c.y - body, Colour(0xff3a3266), c.x + body, c.y + body, false));
        g.fillEllipse(c.x - body, c.y - body, body * 2, body * 2);
        float face = body - 4;
        g.setGradientFill(ColourGradient(Colour(0xff4b3b8f), c.x, c.y - face, Colour(0xff0d0826), c.x, c.y + face, false));
        g.fillEllipse(c.x - face, c.y - face, face * 2, face * 2);
        auto tip = c.getPointOnCircumference(face - 5, ang);
        g.setColour(cyan.withAlpha(0.35f)); g.fillEllipse(tip.x - 6, tip.y - 6, 12, 12);
        g.setColour(Colours::white); g.drawLine({c.getPointOnCircumference(face * 0.35f, ang), tip}, 2.5f);
        g.fillEllipse(tip.x - 2.5f, tip.y - 2.5f, 5, 5);
    }
    void drawButtonBackground(Graphics& g, Button& b, const Colour&, bool over, bool down) override {
        auto r = b.getLocalBounds().toFloat().reduced(3);
        bool on = b.getToggleState() || down;
        auto glow = b.getButtonText() == "STOP" ? pink : cyan;
        float round = b.getButtonText() == "STOP" ? r.getHeight() * 0.5f : 7.f;
        g.setColour(glow.withAlpha(on ? 0.45f : over ? 0.28f : 0.12f)); g.fillRoundedRectangle(r.expanded(3), round + 3);
        g.setGradientFill(ColourGradient(on ? Colour(0xffff9be8) : Colour(0xff4a3a92), 0, r.getY(),
                                         on ? Colour(0xff8a1670) : Colour(0xff0f0930), 0, r.getBottom(), false));
        g.fillRoundedRectangle(r, round);
        g.setColour(Colours::white.withAlpha(0.18f)); g.fillRoundedRectangle(r.reduced(5, 3).withHeight(r.getHeight() * 0.35f), round * 0.6f);
        g.setColour(glow); g.drawRoundedRectangle(r, round, 1.5f);
    }
    void drawButtonText(Graphics& g, TextButton& b, bool, bool) override {
        g.setColour(Colours::white);
        g.setFont(FontOptions(b.getButtonText() == "STOP" ? 22.f : 15.f, Font::bold));
        g.drawText(b.getButtonText(), b.getLocalBounds(), Justification::centred);
    }
    void drawToggleButton(Graphics& g, ToggleButton& t, bool over, bool) override {
        auto r = t.getLocalBounds().toFloat();
        bool on = t.getToggleState();
        Rectangle<float> sw(r.getX() + 2, r.getCentreY() - 9, 36, 18);
        g.setColour(on ? Colour(0xff8a1670) : Colour(0xff1a1244)); g.fillRoundedRectangle(sw, 9);
        g.setColour(on ? pink : cyan.withAlpha(over ? 0.9f : 0.5f)); g.drawRoundedRectangle(sw, 9, 1.5f);
        g.setColour(on ? Colours::white : Colour(0xff8f86bd)); g.fillEllipse(on ? sw.getRight() - 16 : sw.getX() + 2, sw.getY() + 2, 14, 14);
        g.setColour(Colours::white); g.setFont(14.f);
        g.drawText(t.getButtonText(), r.withTrimmedLeft(44), Justification::centredLeft);
    }
    void drawComboBox(Graphics& g, int w, int h, bool, int, int, int, int, ComboBox&) override {
        g.setColour(Colour(0xff120b36)); g.fillRoundedRectangle(0, 0, (float)w, (float)h, 6);
        g.setColour(cyan.withAlpha(0.7f)); g.drawRoundedRectangle(0.75f, 0.75f, (float)w - 1.5f, (float)h - 1.5f, 6, 1.5f);
        Path a; a.addTriangle((float)w - 18, (float)h * 0.4f, (float)w - 8, (float)h * 0.4f, (float)w - 13, (float)h * 0.65f);
        g.setColour(pink); g.fillPath(a);
    }
};

static Font ui(float h, float spacing = 0.f) {
    return Font(FontOptions("Bahnschrift", h, Font::bold)).withExtraKerningFactor(spacing);
}
static void chromeText(Graphics& g, const String& text, float cy, float h, float spacing) {
    GlyphArrangement ga; ga.addLineOfText(ui(h, spacing).withHorizontalScale(1.15f), text, 0, 0);
    Path p; ga.createPath(p);
    auto b = p.getBounds();
    p.applyTransform(AffineTransform::shear(-0.18f, 0).translated(410 - b.getCentreX() + 0.18f * b.getCentreY(), cy - b.getCentreY()));
    b = p.getBounds();
    for (float w : { 12.f, 7.f, 3.f }) { g.setColour(pink.withAlpha(0.16f)); g.strokePath(p, PathStrokeType(w)); }
    ColourGradient c(Colours::white, 0, b.getY(), Colour(0xffff7be0), 0, b.getBottom(), false);
    c.addColour(0.48, cyan); c.addColour(0.52, Colour(0xff2a1670));
    g.setGradientFill(c); g.fillPath(p);
    g.setColour(Colours::white.withAlpha(0.8f)); g.strokePath(p, PathStrokeType(0.7f));
}

static const StringArray presetNames {"Clean Slate","Sidechain Pump","Trance Gate","Half Time","Tape Dip","Pitch Dive Drop",
    "Auto Pan","Filter Sweep","High Voice","Deep Voice","Blown Out","Alien Radio"};

class Editor : public AudioProcessorEditor, private Timer {
    FridayShaper& proc; StarLook look; Image back; int lane = 0, last = -1;
    OwnedArray<Slider> sliders; OwnedArray<Label> labels; OwnedArray<APVTS::SliderAttachment> sa;
    OwnedArray<TextButton> tabs; TextButton clear{"Reset Lane"}; ComboBox preset, loop, type;
    std::unique_ptr<APVTS::ComboBoxAttachment> la, ta;
    const Rectangle<float> pad{40, 118, 740, 184};
    void set(const char* id, float v) { auto* p = proc.state.getParameter(id); p->setValueNotifyingHost(p->convertTo0to1(v)); }
    void shape(int l, std::function<float(float)> f) { for (int i = 0; i < PTS; ++i) proc.curve[l][i] = f((float)i / PTS); }
    void load(int n) {
        for (int l = 0; l < LANES; ++l) shape(l, [l](float) { return flat[l]; });
        for (auto& k : knobs) set(k.id, k.def);
        set("loop", 1); set("type", 0);
        auto beat4 = [](float x) { return std::fmod(x * 4, 1.f); };
        if (n == 1) shape(0, [](float x) { return jmin(1.f, x * 1.8f); });
        if (n == 2) { shape(0, [beat4](float x) { return beat4(x) < 0.5f ? 1.f : 0.f; }); set("loop", 2); }
        if (n == 3) { shape(4, [](float x) { return x * 0.5f; }); set("loop", 2); }
        if (n == 4) { shape(4, [](float x) { return x < 0.75f ? 0.f : (x - 0.75f) * (x - 0.75f) * 2; }); set("loop", 3); }
        if (n == 5) { shape(2, [](float x) { return x < 0.5f ? 0.5f : 1.f - x; }); set("loop", 3); }
        if (n == 6) shape(3, [](float x) { return 0.5f + 0.5f * std::sin(x * MathConstants<float>::twoPi); });
        if (n == 7) { shape(1, [](float x) { return 0.35f + 0.65f * x; }); set("loop", 3); }
        if (n == 8) { set("vpitch", 4); set("layer", 0.2f); set("drive", 0.15f); }
        if (n == 9) { set("vpitch", -4); set("layer", 0.3f); set("drive", 0.2f); }
        if (n == 10) { set("drive", 0.8f); set("type", 2); }
        if (n == 11) { set("vpitch", 7); set("drive", 0.5f); set("type", 3); shape(1, [](float) { return 0.75f; }); }
        repaint();
    }
    void draw(Point<float> pt) {
        int i = jlimit(0, PTS - 1, (int)((pt.x - pad.getX()) / pad.getWidth() * PTS));
        float v = jlimit(0.f, 1.f, (pad.getBottom() - pt.y) / pad.getHeight());
        float from = last < 0 ? v : proc.curve[lane][last].load();
        int s = last < 0 ? i : last;
        for (int k = jmin(s, i); k <= jmax(s, i); ++k)
            proc.curve[lane][k] = i == s ? v : from + (v - from) * (float)(k - s) / (float)(i - s);
        last = i; repaint();
    }
    void timerCallback() override { repaint(0, 0, 820, 320); }
    void makeBack() {
        back = Image(Image::RGB, 1640, 1120, true); Graphics g(back); g.addTransform(AffineTransform::scale(2));
        g.setGradientFill(ColourGradient(Colour(0xff02010a), 0, 0, Colour(0xff1a0b45), 0, 560, false)); g.fillAll();
        auto cloud = [&](float x, float y, float r, Colour c) {
            g.setGradientFill(ColourGradient(c.withAlpha(0.28f), x, y, c.withAlpha(0.f), x + r, y, true));
            g.fillEllipse(x - r, y - r, r * 2, r * 2);
        };
        cloud(130, 120, 260, Colour(0xff7b2cff)); cloud(720, 250, 280, Colour(0xffff2fb3));
        cloud(410, 180, 190, Colour(0xff1fd8ff)); cloud(250, 540, 300, Colour(0xff2a4bff));
        Random r(11);
        for (int i = 0; i < 420; ++i) {
            float x = r.nextFloat() * 820, y = r.nextFloat() * 560, z = 0.4f + std::pow(r.nextFloat(), 4.f) * 2.2f;
            g.setColour(Colours::white.withAlpha(0.3f + r.nextFloat() * 0.6f)); g.fillEllipse(x, y, z, z);
        }
        g.setColour(pink.withAlpha(0.16f));
        for (int i = -10; i <= 10; ++i) g.drawLine(410 + i * 24.f, 440, 410 + i * 110.f, 560, 1);
        for (float y = 446; y < 560; y += (y - 438) * 0.35f) g.drawLine(0, y, 820, y, 1);
        g.setGradientFill(ColourGradient(Colour(0xffffb3ec), 726, 14, Colour(0xff2b0f66), 766, 58, false));
        g.fillEllipse(722, 14, 44, 44);
        Path ring; ring.addEllipse(704, 29, 80, 14);
        g.setColour(cyan.withAlpha(0.8f)); g.strokePath(ring, PathStrokeType(1.5f), AffineTransform::rotation(-0.3f, 744, 36));
        g.setColour(Colour(0xff8f86bd)); g.drawRoundedRectangle(5, 5, 810, 550, 14, 2);
        g.setColour(Colours::white.withAlpha(0.25f)); g.drawRoundedRectangle(9, 9, 802, 542, 11, 1);
        const char* titles[] = { "VOICE + DIRT", "LOOP + DIRT TYPE" };
        for (int i = 0; i < 2; ++i) {
            float y = 334.f + 112.f * (float)i;
            g.setGradientFill(ColourGradient(Colour(0xcc231663), 0, y, Colour(0xcc090420), 0, y + 108, false));
            g.fillRoundedRectangle(24, y, 772, 108, 14);
            g.setGradientFill(ColourGradient(cyan.withAlpha(0.8f), 24, y, pink.withAlpha(0.8f), 796, y, false));
            g.drawRoundedRectangle(24, y, 772, 108, 14, 1.3f);
            g.setColour(Colour(0xff12092f)); g.fillRoundedRectangle(40, y - 7, 112, 14, 7);
            g.setColour(cyan); g.setFont(ui(10.f, 0.15f)); g.drawText(titles[i], 40, (int)y - 7, 112, 14, Justification::centred);
        }
    }
public:
    Editor(FridayShaper& p) : AudioProcessorEditor(p), proc(p) {
        setLookAndFeel(&look); look.setDefaultSansSerifTypefaceName("Bahnschrift"); makeBack();
        for (auto& k : knobs) {
            auto* sl = sliders.add(new Slider(Slider::RotaryHorizontalVerticalDrag, Slider::TextBoxBelow));
            auto* lb = labels.add(new Label({}, String(k.name).toUpperCase())); lb->setJustificationType(Justification::centred);
            lb->setFont(ui(13.f, 0.12f)); addAndMakeVisible(sl); addAndMakeVisible(lb);
            sa.add(new APVTS::SliderAttachment(p.state, k.id, *sl)); sl->setNumDecimalPlacesToDisplay(2); sl->updateText();
        }
        static const char* names[] = {"Volume","Filter","Pitch","Pan","Time"};
        for (int i = 0; i < LANES; ++i) {
            auto* t = tabs.add(new TextButton(names[i])); t->setRadioGroupId(1); t->setClickingTogglesState(true);
            t->onClick = [this, i] { lane = i; repaint(); }; addAndMakeVisible(t);
        }
        tabs[0]->setToggleState(true, dontSendNotification);
        preset.addItemList(presetNames, 1); preset.setTextWhenNothingSelected("Choose a preset");
        preset.onChange = [this] { if (preset.getSelectedItemIndex() >= 0) load(preset.getSelectedItemIndex()); };
        loop.addItemList(loops, 1); type.addItemList(dirt, 1);
        la = std::make_unique<APVTS::ComboBoxAttachment>(p.state, "loop", loop);
        ta = std::make_unique<APVTS::ComboBoxAttachment>(p.state, "type", type);
        clear.onClick = [this] { shape(lane, [this](float) { return flat[lane]; }); repaint(); };
        for (auto* c : std::initializer_list<Component*>{&preset,&loop,&type,&clear}) addAndMakeVisible(c);
        setSize(820, 560); startTimerHz(30);
    }
    ~Editor() override { stopTimer(); setLookAndFeel(nullptr); }
    void mouseDown(const MouseEvent& e) override { last = -1; if (pad.contains(e.position)) draw(e.position); }
    void mouseDrag(const MouseEvent& e) override { if (pad.contains(e.mouseDownPosition)) draw(e.position); }
    void paint(Graphics& g) override {
        g.drawImage(back, Rectangle<float>(0, 0, 820, 560));
        chromeText(g, "FRIDAYSHAPER", 31, 40, 0.06f);
        g.setColour(lime); g.setFont(ui(11.f, 0.45f)); g.drawText("BY PERCFRIDAY", 0, 52, 820, 14, Justification::centred);
        g.setColour(Colour(0xdd0b0628)); g.fillRoundedRectangle(pad, 8);
        g.setColour(cyan.withAlpha(0.15f));
        for (int i = 1; i < 8; ++i) g.drawVerticalLine((int)(pad.getX() + pad.getWidth() * (float)i / 8), pad.getY(), pad.getBottom());
        for (int i = 1; i < 4; ++i) g.drawHorizontalLine((int)(pad.getY() + pad.getHeight() * (float)i / 4), pad.getX(), pad.getRight());
        Path path;
        for (int i = 0; i <= PTS; ++i) {
            float x = pad.getX() + pad.getWidth() * (float)i / PTS, y = pad.getBottom() - pad.getHeight() * proc.curve[lane][i % PTS].load();
            if (i == 0) path.startNewSubPath(x, y); else path.lineTo(x, y);
        }
        g.setColour(pink.withAlpha(0.25f)); g.strokePath(path, PathStrokeType(9));
        g.setColour(pink); g.strokePath(path, PathStrokeType(2.5f));
        g.setColour(Colours::white.withAlpha(0.8f)); g.fillRect(pad.getX() + pad.getWidth() * proc.head.load(), pad.getY(), 2.f, pad.getHeight());
        g.setColour(cyan); g.drawRoundedRectangle(pad, 8, 1.3f);
        g.setFont(ui(11.f, 0.2f)); g.drawText("CLICK AND DRAG TO DRAW", 40, 304, 740, 14, Justification::right);
    }
    void resized() override {
        for (int i = 0; i < LANES; ++i) tabs[i]->setBounds(40 + i * 108, 76, 102, 34);
        preset.setBounds(590, 78, 190, 30);
        for (int i = 0; i < sliders.size(); ++i) {
            int x = 35 + i * 150; labels[i]->setBounds(x, 340, 150, 18); sliders[i]->setBounds(x + 25, 358, 100, 82);
        }
        loop.setBounds(100, 485, 180, 32); type.setBounds(320, 485, 180, 32); clear.setBounds(540, 483, 180, 36);
    }
};

AudioProcessorEditor* FridayShaper::createEditor() { return new Editor(*this); }
AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new FridayShaper(); }
