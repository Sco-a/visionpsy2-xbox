// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// Pithos-style TV shell, rebuilt from the r61/r66 description in native
// C++/WinRT XAML. No markup compiler, no WebView2, no new NuGet package.
// Additive: instantiated only when LocalState\pithos-tv.flag opts in.
//
// The view owns the *drawing* only. Every control a MainPageController method
// may reach (status, input, output, buttons, API panel, log) is created here
// and exposed so MainPage.cpp can point its existing members at it, leaving
// inference/history/settings/autopilot untouched.

#pragma once

#ifdef XLLAMA_UWP

    #include "pch.h"

    #include <winrt/Windows.UI.Xaml.Shapes.h>

    #include <memory>
    #include <string>

namespace xllama::tv {

// Status tone of the header pill. MainPageController maps its StatusKind here.
enum class Tone { Info, Working, Success, Error };

class PithosTvView : public std::enable_shared_from_this<PithosTvView> {
  public:
    using Border = winrt::Windows::UI::Xaml::Controls::Border;
    using Button = winrt::Windows::UI::Xaml::Controls::Button;
    using Grid = winrt::Windows::UI::Xaml::Controls::Grid;
    using ProgressBar = winrt::Windows::UI::Xaml::Controls::ProgressBar;
    using RichTextBlock = winrt::Windows::UI::Xaml::Controls::RichTextBlock;
    using ScrollViewer = winrt::Windows::UI::Xaml::Controls::ScrollViewer;
    using StackPanel = winrt::Windows::UI::Xaml::Controls::StackPanel;
    using TextBlock = winrt::Windows::UI::Xaml::Controls::TextBlock;
    using TextBox = winrt::Windows::UI::Xaml::Controls::TextBox;
    using Ellipse = winrt::Windows::UI::Xaml::Shapes::Ellipse;

    // Build the full tree. |show_stop_server| is false in the Store SKU, which
    // has no LAN endpoint to stop.
    void Build(bool show_stop_server);

    Grid Root() const {
        return m_root;
    }

    // Controls the controller adopts (see MainPageController::BuildTvUI).
    TextBlock ModelText() const {
        return m_modelText;
    }
    TextBlock StatusText() const {
        return m_statusText;
    }
    ProgressBar LoadingBar() const {
        return m_loadingBar;
    }
    Button RunButton() const {
        return m_runButton;
    }
    Button CancelButton() const {
        return m_cancelButton;
    }
    Button NewChatButton() const {
        return m_newButton;
    }
    Button HistoryButton() const {
        return m_historyButton;
    }
    Button SettingsButton() const {
        return m_settingsButton;
    }
    Button ImageButton() const {
        return m_imageButton;
    }
    Button StopServerButton() const {
        return m_stopButton;
    }
    TextBox InputBox() const {
        return m_input;
    }
    RichTextBlock AssistantBody() const {
        return m_assistantBody;
    }
    ScrollViewer ChatScroll() const {
        return m_chatScroll;
    }
    TextBlock MetricsText() const {
        return m_metricsText;
    }
    StackPanel ApiPanel() const {
        return m_apiPanel;
    }
    TextBlock ApiEndpointText() const {
        return m_apiEndpointText;
    }
    TextBlock ApiNowText() const {
        return m_apiNowText;
    }
    TextBlock ApiCountsText() const {
        return m_apiCountsText;
    }
    TextBlock ApiErrorText() const {
        return m_apiErrorText;
    }
    Border DebugPanel() const {
        return m_debugPanel;
    }
    TextBlock DebugText() const {
        return m_debugText;
    }
    TextBlock InfoText() const {
        return m_infoText;
    }

    // Chat bubbles. AddUserBubble removes the initial hint on first use;
    // AddAssistantBubble returns a fresh RichTextBlock the controller can use
    // as m_outputBody for streaming this turn.
    void AddUserBubble(std::wstring const& text);
    RichTextBlock AddAssistantBubble();

    // mainpage-history.cpp clears m_outputBody.Blocks() on NewChat and on a
    // history load. BlockCollection has no change event, so the 500 ms tail
    // tick watches the first block identity and resets the bubble list when a
    // rebuild replaces it, without editing that file.
    void WatchHistory(RichTextBlock const& body);

    void SetTone(Tone tone);
    void SetBusy(bool busy);
    // Tail of LocalState\xllama.log, 500 ms polling, auto-follow unless the
    // user has scrolled up. Self-contained: no controller callback needed.
    void StartLogTail();

  private:
    void CheckHistoryReset();
    void RefreshLog();
    void ResetBubblesTo(RichTextBlock const& body);
    void ScrollChatToEnd();

    Grid m_root{nullptr};
    TextBlock m_modelText{nullptr};
    TextBlock m_statusText{nullptr};
    ProgressBar m_loadingBar{nullptr};
    Button m_runButton{nullptr};
    Button m_cancelButton{nullptr};
    Button m_newButton{nullptr};
    Button m_historyButton{nullptr};
    Button m_settingsButton{nullptr};
    Button m_imageButton{nullptr};
    Button m_stopButton{nullptr};
    TextBox m_input{nullptr};
    RichTextBlock m_assistantBody{nullptr};
    StackPanel m_chatList{nullptr};
    ScrollViewer m_chatScroll{nullptr};
    TextBlock m_metricsText{nullptr};
    StackPanel m_apiPanel{nullptr};
    TextBlock m_apiEndpointText{nullptr};
    TextBlock m_apiNowText{nullptr};
    TextBlock m_apiCountsText{nullptr};
    TextBlock m_apiErrorText{nullptr};
    Border m_debugPanel{nullptr};
    TextBlock m_debugText{nullptr};
    TextBlock m_infoText{nullptr};
    TextBlock m_hint{nullptr};
    Ellipse m_dot{nullptr};
    Border m_pill{nullptr};
    TextBlock m_logText{nullptr};
    ScrollViewer m_logScroll{nullptr};
    winrt::Windows::UI::Xaml::DispatcherTimer m_logTimer{nullptr};
    winrt::event_token m_logTickToken{};
    winrt::event_token m_logScrollToken{};
    RichTextBlock m_watchedBody{nullptr};
    winrt::Windows::UI::Xaml::Documents::Block m_watchedFirstBlock{nullptr};
    bool m_logAtBottom{true};
};

} // namespace xllama::tv

#endif // XLLAMA_UWP
