// Copyright (c) 2024 Gianluca Mazza
// SPDX-License-Identifier: MIT
//
// MainPageController: image dialog (unavailable stub). Split out of MainPage.cpp (#549); shared
// includes and helpers are in mainpage-internal.h.

#include "mainpage-internal.h"

#ifdef XLLAMA_UWP

namespace xllama {

// ---------------------------------------------------------------------------
// ShowImageDialog — currently reports unavailable (no diffusion backend
// in this fork); kept as the entry point for a future backend. The dialog
// is a viewer plus the unavailable note: no prompt/steps/seed controls,
// because nothing in this build could consume them.
// ---------------------------------------------------------------------------

winrt::fire_and_forget MainPageController::ShowImageDialog() {
    auto self = shared_from_this();
    if (m_is_running.load())
        co_return;

    winrt::Windows::UI::Xaml::Controls::StackPanel panel;
    panel.Orientation(Orientation::Vertical);
    panel.Spacing(12);

    // Last generated image (if any) — loaded from LocalState via a stream so a
    // regenerated file is never masked by URI caching.
    winrt::Windows::UI::Xaml::Controls::TextBlock imgStatus;
    imgStatus.TextWrapping(TextWrapping::Wrap);
    panel.Children().Append(imgStatus);
    try {
        auto local = ApplicationData::Current().LocalFolder();
        auto file = co_await local.GetFileAsync(L"diffuse-out.png");
        auto stream = co_await file.OpenAsync(winrt::Windows::Storage::FileAccessMode::Read);
        winrt::Windows::UI::Xaml::Media::Imaging::BitmapImage bmp;
        co_await bmp.SetSourceAsync(stream);
        winrt::Windows::UI::Xaml::Controls::Image img;
        img.Source(bmp);
        img.MaxHeight(320);
        imgStatus.Text(L"Last generated image (512×512):");
        panel.Children().Append(img);
    } catch (...) {
        imgStatus.Text(L"No image generated yet.");
    }

    winrt::Windows::UI::Xaml::Controls::TextBlock lastSeed;
    lastSeed.Opacity(0.7);
    const std::string previous_seed = ::xllama::read_local_text("diffuse-seed.txt");
    lastSeed.Text(previous_seed.empty()
                      ? L"Last seed: none"
                      : L"Last seed: " + ::xllama::utf8_to_wstring(previous_seed));
    panel.Children().Append(lastSeed);

    winrt::Windows::UI::Xaml::Controls::TextBlock note;
    note.TextWrapping(TextWrapping::Wrap);
    note.Opacity(0.7);
    note.Text(L"Image generation is not available in this build.");
    panel.Children().Append(note);

    winrt::Windows::UI::Xaml::Controls::ScrollViewer sv;
    sv.Content(panel);
    sv.MaxHeight(480);
    sv.VerticalScrollBarVisibility(ScrollBarVisibility::Auto);

    winrt::Windows::UI::Xaml::Controls::ContentDialog dlg;
    dlg.Title(winrt::box_value(L"Image generation"));
    dlg.Content(sv);
    dlg.CloseButtonText(L"Close");
    dlg.XamlRoot(m_root.XamlRoot());
    ApTrackDialog(dlg);

    (void)co_await dlg.ShowAsync();
    co_return;
}

} // namespace xllama

#endif // XLLAMA_UWP
