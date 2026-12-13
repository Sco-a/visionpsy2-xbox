// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// Pithos-style TV shell (r61/r66). The hierarchy, palette and focus pattern
// follow the Pithos.X server screen; the data sources stay xllama's. The mark
// is an inline Path literal so no asset, XamlReader file I/O or package change
// is needed. MIT credit for the design: Copyright (c) 2026 benmaster82.

#include "pithos-tv-view.h"

#ifdef XLLAMA_UWP

    #include <algorithm>
    #include <chrono>
    #include <filesystem>
    #include <fstream>
    #include <string_view>
    #include <vector>

using namespace winrt;
using namespace winrt::Windows::Foundation;
using namespace winrt::Windows::UI;
using namespace winrt::Windows::UI::Text;
using namespace winrt::Windows::UI::Xaml;
using namespace winrt::Windows::UI::Xaml::Controls;
using namespace winrt::Windows::UI::Xaml::Documents;
using namespace winrt::Windows::UI::Xaml::Media;
namespace Docs = winrt::Windows::UI::Xaml::Documents;

namespace xllama::tv {

namespace {

// Pithos palette (app.cpp:321-324, MIT). Kept as exact RGB values so the TV
// palette is ice, not the system accent green.
constexpr uint32_t kBg = 0x0b0e12;
constexpr uint32_t kPanel = 0x12171d;
constexpr uint32_t kLine = 0x222b35;
constexpr uint32_t kWhite = 0xffffff;
constexpr uint32_t kText = 0xe6f2f8;
constexpr uint32_t kIce = 0xa9cfe0;
constexpr uint32_t kMuted = 0x8696a4;
constexpr uint32_t kLogText = 0xb9c8d4;
constexpr uint32_t kUser = 0x1e3040;
constexpr uint32_t kReply = 0x1a2028;
constexpr uint32_t kAmber = 0xd9a520;
constexpr uint32_t kRed = 0xd13438;

winrt::Windows::UI::Color ColorOf(uint32_t rgb) {
    return {255, static_cast<uint8_t>(rgb >> 16), static_cast<uint8_t>(rgb >> 8),
            static_cast<uint8_t>(rgb)};
}

SolidColorBrush BrushOf(uint32_t rgb) {
    return SolidColorBrush(ColorOf(rgb));
}

GridLength Star(double v = 1.0) {
    return GridLengthHelper::FromValueAndType(v, GridUnitType::Star);
}
GridLength Fit() {
    return GridLengthHelper::Auto();
}

void Rows(Grid const& g, std::initializer_list<GridLength> lengths) {
    for (auto const& l : lengths) {
        RowDefinition d;
        d.Height(l);
        g.RowDefinitions().Append(d);
    }
}

void Cols(Grid const& g, std::initializer_list<GridLength> lengths) {
    for (auto const& l : lengths) {
        ColumnDefinition d;
        d.Width(l);
        g.ColumnDefinitions().Append(d);
    }
}

void Place(Grid const& g, FrameworkElement const& e, int row, int col = 0) {
    Grid::SetRow(e, row);
    Grid::SetColumn(e, col);
    g.Children().Append(e);
}

TextBlock MakeText(hstring const& s, double size, uint32_t rgb, bool bold = false) {
    TextBlock t;
    t.Text(s);
    t.FontSize(size);
    t.Foreground(BrushOf(rgb));
    if (bold)
        t.FontWeight(FontWeights::SemiBold());
    t.TextWrapping(TextWrapping::Wrap);
    return t;
}

Border MakePanel(UIElement const& child) {
    Border b;
    b.Background(BrushOf(kPanel));
    b.BorderBrush(BrushOf(kLine));
    b.BorderThickness(ThicknessHelper::FromLengths(1, 1, 1, 1));
    b.CornerRadius(CornerRadius{8, 8, 8, 8});
    b.Padding(ThicknessHelper::FromLengths(18, 14, 18, 14));
    b.Child(child);
    return b;
}

Border MakeBubble(UIElement const& child, bool user) {
    Border b;
    b.Child(child);
    b.CornerRadius(CornerRadius{10, 10, 10, 10});
    b.Padding(ThicknessHelper::FromLengths(14, 9, 14, 10));
    b.MaxWidth(520);
    b.Background(BrushOf(user ? kUser : kReply));
    b.HorizontalAlignment(user ? HorizontalAlignment::Right : HorizontalAlignment::Left);
    return b;
}

Button CompactButton(hstring const& label) {
    Button b;
    b.Content(box_value(label));
    b.FontSize(13);
    b.Padding(ThicknessHelper::FromLengths(10, 4, 10, 5));
    b.VerticalAlignment(VerticalAlignment::Center);
    return b;
}

// Strip ANSI SGR sequences and CR progress output, keep last |max_lines| rows.
std::wstring CleanLogTail(std::string const& raw, size_t max_lines) {
    std::string clean;
    clean.reserve(raw.size());
    for (size_t i = 0; i < raw.size(); ++i) {
        if (raw[i] == 0x1b && i + 1 < raw.size() && raw[i + 1] == '[') {
            i += 2;
            while (i < raw.size() && !(raw[i] >= '@' && raw[i] <= '~'))
                ++i;
            continue;
        }
        if (raw[i] != '\r')
            clean.push_back(raw[i]);
    }
    std::vector<std::string> lines;
    size_t begin = 0;
    for (size_t i = 0; i < clean.size(); ++i) {
        if (clean[i] == '\n') {
            lines.emplace_back(clean.substr(begin, i - begin));
            begin = i + 1;
        }
    }
    if (begin < clean.size())
        lines.emplace_back(clean.substr(begin));
    if (lines.size() > max_lines)
        lines.erase(lines.begin(), lines.end() - static_cast<std::ptrdiff_t>(max_lines));
    std::string tail;
    for (auto const& line : lines) {
        tail += line;
        tail.push_back('\n');
    }
    return winrt::to_hstring(std::string_view(tail)).c_str();
}

} // namespace

void PithosTvView::Build(bool show_stop_server) {
    m_root = Grid();
    m_root.Background(BrushOf(kBg));
    // Xbox lays apps out at 960x540 effective; 48/27 is the app's existing 5%
    // safe area and keeps the 16:9 corners clear of the shell.
    m_root.Padding(ThicknessHelper::FromLengths(48, 27, 48, 27));
    m_root.RowSpacing(14);
    Rows(m_root, {Fit(), Star()});

    // ---- header: mark / title / state pill / Stop server ----
    Grid head;
    head.ColumnSpacing(16);
    Cols(head, {Fit(), Star(), Fit(), Fit()});
    try {
        // Inline vector mark (a diamond with an eye), rotated like Pithos.
        auto mark = Markup::XamlReader::Load(
                        L"<Path xmlns='http://schemas.microsoft.com/winfx/2006/xaml/presentation' "
                        L"Stretch='Uniform' Data='F0 M24 2 L45 24 L24 46 L3 24 Z "
                        L"M24 12 L14 24 L24 36 L34 24 Z'/>")
                        .as<Shapes::Path>();
        mark.Fill(BrushOf(kWhite));
        mark.Width(52);
        mark.Height(52);
        RotateTransform rotation;
        rotation.Angle(-9);
        mark.RenderTransform(rotation);
        mark.RenderTransformOrigin(Point{0.5f, 0.5f});
        Place(head, mark, 0, 0);
    } catch (...) {
        // The mark is decoration; a parse failure must not block the TV tree.
    }

    StackPanel title;
    title.VerticalAlignment(VerticalAlignment::Center);
    TextBlock name;
    name.FontSize(32);
    name.FontWeight(FontWeights::SemiBold());
    name.TextWrapping(TextWrapping::NoWrap);
    Docs::Run product;
    product.Text(L"Pithos");
    product.Foreground(BrushOf(kWhite));
    Docs::Run suffix;
    suffix.Text(L".TV");
    suffix.Foreground(BrushOf(kIce));
    name.Inlines().Append(product);
    name.Inlines().Append(suffix);
    title.Children().Append(name);
    title.Children().Append(
        MakeText(L"Ministral 3 on Xbox One \u00b7 chat and local API", 13, kMuted));
    m_loadingBar = ProgressBar();
    m_loadingBar.IsIndeterminate(true);
    m_loadingBar.Visibility(Visibility::Collapsed);
    m_loadingBar.Margin(ThicknessHelper::FromLengths(0, 8, 0, 0));
    title.Children().Append(m_loadingBar);
    Place(head, title, 0, 1);

    m_pill = Border();
    m_pill.CornerRadius(CornerRadius{18, 18, 18, 18});
    m_pill.Padding(ThicknessHelper::FromLengths(14, 7, 18, 7));
    m_pill.BorderThickness(ThicknessHelper::FromLengths(1, 1, 1, 1));
    m_pill.BorderBrush(BrushOf(kLine));
    m_pill.Background(BrushOf(kPanel));
    m_pill.VerticalAlignment(VerticalAlignment::Center);
    StackPanel pill;
    pill.Orientation(Orientation::Horizontal);
    pill.Spacing(9);
    m_dot = Shapes::Ellipse();
    m_dot.Width(11);
    m_dot.Height(11);
    m_dot.VerticalAlignment(VerticalAlignment::Center);
    m_dot.Fill(BrushOf(kIce));
    m_statusText = MakeText(L"Loading model...", 15, kText, true);
    pill.Children().Append(m_dot);
    pill.Children().Append(m_statusText);
    m_pill.Child(pill);
    Place(head, m_pill, 0, 2);

    m_stopButton = Button();
    m_stopButton.Content(box_value(L"Stop server"));
    m_stopButton.Padding(ThicknessHelper::FromLengths(18, 8, 18, 8));
    m_stopButton.VerticalAlignment(VerticalAlignment::Center);
    if (!show_stop_server)
        m_stopButton.Visibility(Visibility::Collapsed);
    Place(head, m_stopButton, 0, 3);
    Place(m_root, head, 0);

    // ---- body: chat (60%) / connect + log (40%) ----
    Grid body;
    body.ColumnSpacing(14);
    Cols(body, {Star(3), Star(2)});

    Grid chat;
    chat.RowSpacing(10);
    Rows(chat, {Fit(), Star(), Fit(), Fit()});
    Grid top;
    top.ColumnSpacing(10);
    top.RowSpacing(8);
    Cols(top, {Star(), Fit()});
    Rows(top, {Fit(), Fit()});
    StackPanel names;
    names.Children().Append(MakeText(L"Chat", 17, kText, true));
    names.Children().Append(
        MakeText(L"Talks to the model on this console. No commands or tools.", 12, kMuted));
    Place(top, names, 0, 0);
    m_newButton = CompactButton(L"New chat");
    Place(top, m_newButton, 0, 1);
    StackPanel bar;
    bar.Orientation(Orientation::Horizontal);
    bar.Spacing(8);
    m_settingsButton = CompactButton(L"Settings");
    m_historyButton = CompactButton(L"History");
    m_imageButton = CompactButton(L"Image");
    bar.Children().Append(m_settingsButton);
    bar.Children().Append(m_historyButton);
    bar.Children().Append(m_imageButton);
    Place(top, bar, 1, 0);
    Grid::SetColumnSpan(bar, 2);
    Place(chat, top, 0);

    m_chatList = StackPanel();
    m_chatList.Spacing(10);
    m_chatList.Padding(ThicknessHelper::FromLengths(0, 0, 12, 0));
    m_hint =
        MakeText(L"Select the box below and press A to type. The answer appears here.", 15, kMuted);
    m_hint.Margin(ThicknessHelper::FromLengths(0, 12, 0, 0));
    m_chatList.Children().Append(m_hint);
    m_chatScroll = ScrollViewer();
    m_chatScroll.Content(m_chatList);
    m_chatScroll.IsTabStop(true); // focusable so the D-pad can scroll the history
    m_chatScroll.VerticalScrollBarVisibility(ScrollBarVisibility::Auto);
    Place(chat, m_chatScroll, 1);

    Grid bottom;
    bottom.ColumnSpacing(10);
    Cols(bottom, {Star(), Fit()});
    m_input = TextBox();
    m_input.PlaceholderText(L"Write a message");
    m_input.FontSize(16);
    m_input.TextWrapping(TextWrapping::Wrap);
    m_input.AcceptsReturn(true);
    m_input.IsSpellCheckEnabled(false);
    // A is still a deliberate user interaction; programmatic focus must never
    // slide the on-screen keyboard over the answer (r61 §2, xllama #keyboard).
    m_input.PreventKeyboardDisplayOnProgrammaticFocus(true);
    {
        namespace Input = winrt::Windows::UI::Xaml::Input;
        Input::InputScopeName scope_name;
        scope_name.NameValue(Input::InputScopeNameValue::Chat);
        Input::InputScope scope;
        scope.Names().Append(scope_name);
        m_input.InputScope(scope);
    }
    Place(bottom, m_input, 0, 0);
    m_runButton = Button();
    m_runButton.Content(box_value(L"Send"));
    m_runButton.MinWidth(96);
    m_runButton.VerticalAlignment(VerticalAlignment::Stretch);
    Place(bottom, m_runButton, 0, 1);
    Place(chat, bottom, 2);

    m_metricsText = MakeText(L"", 13, kMuted);
    m_metricsText.TextTrimming(TextTrimming::CharacterEllipsis);
    Place(chat, m_metricsText, 3);
    Place(body, MakePanel(chat), 0, 0);

    Grid side;
    side.RowSpacing(14);
    Rows(side, {Fit(), Star()});
    StackPanel info;
    info.Spacing(8);
    info.Children().Append(MakeText(L"Connect", 17, kText, true));
    // 11434 is xllama's default API port; mainpage-api.cpp replaces these
    // lines with the resolved console IP as soon as the server status is read.
    m_infoText = MakeText(L"Web chat: http://<console IP>:11434\n"
                          L"OpenAI API: /v1 (opt-in via Settings)\n"
                          L"This chat has no tools; data stays on the console.",
                          13, kText);
    m_infoText.LineHeight(21);
    info.Children().Append(m_infoText);
    m_modelText = MakeText(L"", 13, kIce);
    info.Children().Append(m_modelText);

    m_apiPanel = StackPanel();
    m_apiPanel.Margin(ThicknessHelper::FromLengths(0, 4, 0, 0));
    m_apiPanel.MaxWidth(360);
    m_apiPanel.Visibility(Visibility::Collapsed);
    auto api_line = [](double size, uint32_t rgb) {
        TextBlock t = MakeText(L"", size, rgb);
        t.HorizontalAlignment(HorizontalAlignment::Left);
        t.TextAlignment(TextAlignment::Left);
        t.TextTrimming(TextTrimming::CharacterEllipsis);
        return t;
    };
    m_apiEndpointText = api_line(15, kIce);
    m_apiEndpointText.FontWeight(FontWeights::SemiBold());
    m_apiNowText = api_line(13, kText);
    m_apiCountsText = api_line(12, kMuted);
    m_apiErrorText = api_line(12, kRed);
    m_apiErrorText.TextWrapping(TextWrapping::Wrap);
    m_apiErrorText.MaxLines(2);
    m_apiErrorText.Visibility(Visibility::Collapsed);
    m_apiPanel.Children().Append(m_apiEndpointText);
    m_apiPanel.Children().Append(m_apiNowText);
    m_apiPanel.Children().Append(m_apiCountsText);
    m_apiPanel.Children().Append(m_apiErrorText);
    info.Children().Append(m_apiPanel);

    // Kept in the tree (collapsed by default) so the debug-dashboard settings
    // path keeps working with the flag on.
    m_debugPanel = Border();
    m_debugPanel.Visibility(Visibility::Collapsed);
    m_debugPanel.Margin(ThicknessHelper::FromLengths(0, 4, 0, 0));
    m_debugPanel.Padding(ThicknessHelper::FromLengths(12, 8, 12, 8));
    m_debugPanel.BorderThickness(ThicknessHelper::FromLengths(1, 1, 1, 1));
    m_debugPanel.BorderBrush(BrushOf(0x465a64));
    m_debugPanel.Background(SolidColorBrush(winrt::Windows::UI::Color{200, 14, 18, 24}));
    m_debugText = TextBlock();
    m_debugText.FontFamily(FontFamily(L"Consolas"));
    m_debugText.FontSize(14);
    m_debugText.TextWrapping(TextWrapping::Wrap);
    m_debugPanel.Child(m_debugText);
    info.Children().Append(m_debugPanel);
    Place(side, MakePanel(info), 0);

    Grid log;
    log.RowSpacing(8);
    Rows(log, {Fit(), Star()});
    Place(log, MakeText(L"Server log", 17, kText, true), 0);
    // 14 px instead of Pithos' 11: r66 flagged 11 px as too small at 10 feet.
    m_logText = MakeText(L"", 14, kLogText);
    m_logText.FontFamily(FontFamily(L"Consolas, Courier New"));
    m_logScroll = ScrollViewer();
    m_logScroll.Content(m_logText);
    m_logScroll.IsTabStop(true);
    m_logScroll.VerticalScrollBarVisibility(ScrollBarVisibility::Auto);
    Place(log, m_logScroll, 1);
    Place(side, MakePanel(log), 1);
    Place(body, side, 0, 1);
    Place(m_root, body, 1);

    // Hidden Cancel: the chat's Send button turns into Stop while busy, as in
    // Pithos. mainpage-inference.cpp still toggles this button's IsEnabled.
    m_cancelButton = Button();
    m_cancelButton.Content(box_value(L"Cancel"));
    m_cancelButton.Visibility(Visibility::Collapsed);
    m_cancelButton.IsEnabled(false);

    // The controller uses this RichTextBlock as m_outputBody for streaming.
    m_assistantBody = AddAssistantBubble();
}

void PithosTvView::ScrollChatToEnd() {
    if (!m_chatScroll)
        return;
    m_chatScroll.UpdateLayout();
    m_chatScroll.ChangeView(nullptr, m_chatScroll.ScrollableHeight(), nullptr);
}

void PithosTvView::AddUserBubble(std::wstring const& text) {
    if (!m_chatList)
        return;
    if (m_hint) {
        uint32_t index = 0;
        if (m_chatList.Children().IndexOf(m_hint, index))
            m_chatList.Children().RemoveAt(index);
        m_hint = nullptr;
    }
    TextBlock t = MakeText(hstring(text), 16, kText);
    t.LineHeight(24);
    m_chatList.Children().Append(MakeBubble(t, true));
    ScrollChatToEnd();
}

RichTextBlock PithosTvView::AddAssistantBubble() {
    RichTextBlock body;
    body.FontSize(16);
    body.LineHeight(24);
    body.TextWrapping(TextWrapping::Wrap);
    body.IsTextSelectionEnabled(true);
    // MainPageController appends the streaming Paragraph (m_currentParagraph).
    m_chatList.Children().Append(MakeBubble(body, false));
    m_assistantBody = body;
    ScrollChatToEnd();
    return body;
}

void PithosTvView::WatchHistory(RichTextBlock const& body) {
    m_watchedBody = body;
    m_watchedFirstBlock = nullptr;
    if (body && body.Blocks().Size() > 0)
        m_watchedFirstBlock = body.Blocks().GetAt(0);
}

void PithosTvView::CheckHistoryReset() {
    // BlockCollection exposes no VectorChanged event, so detect the rebuild on
    // the 500 ms tail tick instead: NewChat()/RenderConversation() clear the
    // blocks and append a fresh paragraph, while a streaming turn only appends
    // inlines to the paragraph already at index 0.
    if (!m_watchedBody)
        return;
    auto blocks = m_watchedBody.Blocks();
    if (blocks.Size() == 0) {
        m_watchedFirstBlock = nullptr; // mid-rebuild; the next tick settles it
        return;
    }
    auto first = blocks.GetAt(0);
    if (!m_watchedFirstBlock) {
        m_watchedFirstBlock = first;
        return;
    }
    if (first != m_watchedFirstBlock) {
        m_watchedFirstBlock = first;
        ResetBubblesTo(m_watchedBody);
    }
}

void PithosTvView::ResetBubblesTo(RichTextBlock const& body) {
    if (!m_chatList)
        return;
    // NewChat() and RenderConversation() clear m_outputBody.Blocks() before
    // rebuilding it. Drop the old bubbles so a loaded history cannot leave
    // user bubbles from the previous conversation on screen.
    m_chatList.Children().Clear();
    m_hint = nullptr;
    if (body) {
        m_chatList.Children().Append(MakeBubble(body, false));
        m_assistantBody = body;
    }
}

void PithosTvView::SetTone(Tone tone) {
    if (!m_dot)
        return;
    uint32_t dot = kIce;
    uint32_t border = kLine;
    switch (tone) {
    case Tone::Working:
        dot = kAmber;
        border = kAmber;
        break;
    case Tone::Success:
        dot = kIce;
        border = kIce;
        break;
    case Tone::Error:
        dot = kRed;
        border = kRed;
        break;
    default:
        break;
    }
    m_dot.Fill(BrushOf(dot));
    if (m_pill)
        m_pill.BorderBrush(BrushOf(border));
}

void PithosTvView::SetBusy(bool busy) {
    if (m_dot)
        m_dot.Opacity(busy ? 0.55 : 1.0);
}

void PithosTvView::StartLogTail() {
    auto weak = weak_from_this();
    m_logScrollToken = m_logScroll.ViewChanged(
        [weak](IInspectable const&, ScrollViewerViewChangedEventArgs const&) {
            if (auto self = weak.lock()) {
                double sv = self->m_logScroll.ScrollableHeight();
                double vo = self->m_logScroll.VerticalOffset();
                self->m_logAtBottom = (sv - vo < 24.0);
            }
        });
    m_logTimer = DispatcherTimer{};
    m_logTimer.Interval(std::chrono::milliseconds(500));
    m_logTickToken = m_logTimer.Tick([weak](IInspectable const&, IInspectable const&) {
        if (auto self = weak.lock()) {
            self->CheckHistoryReset();
            self->RefreshLog();
        }
    });
    m_logTimer.Start();
    RefreshLog();
    WatchHistory(m_assistantBody);
}

void PithosTvView::RefreshLog() {
    try {
        auto folder = winrt::Windows::Storage::ApplicationData::Current().LocalFolder();
        std::filesystem::path path(std::wstring(folder.Path().c_str()) + L"\\xllama.log");
        std::ifstream in(path, std::ios::binary | std::ios::ate);
        if (!in)
            return;
        const std::streamoff size = in.tellg();
        if (size <= 0)
            return;
        constexpr std::streamoff kMaxBytes = 32 << 10;
        const std::streamoff start = size > kMaxBytes ? size - kMaxBytes : 0;
        in.seekg(start);
        std::string raw(static_cast<size_t>(size - start), '\0');
        in.read(raw.data(), static_cast<std::streamsize>(raw.size()));
        raw.resize(static_cast<size_t>(in.gcount()));

        const std::wstring tail = CleanLogTail(raw, 400);
        hstring next(tail);
        if (m_logText.Text() != next)
            m_logText.Text(next);
        if (m_logAtBottom)
            m_logScroll.ChangeView(nullptr, m_logScroll.ScrollableHeight(), nullptr);
    } catch (...) {
        // A log that is being rewritten must never take the TV view down.
    }
}

} // namespace xllama::tv

#endif // XLLAMA_UWP
