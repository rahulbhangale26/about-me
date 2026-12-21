"""The clean light theme as a Gradio theme. static/theme.css styles the custom HTML on top of it."""

from __future__ import annotations

import gradio as gr

# Design tokens, shared with static/theme.css.
PAGE = "#F8FAFC"
SURFACE = "#FFFFFF"
SUBTLE = "#F1F5F9"
BORDER = "#E2E8F0"
BORDER_STRONG = "#CBD5E1"
TEXT = "#0F172A"
TEXT_SECONDARY = "#475569"
TEXT_MUTED = "#64748B"
ACCENT = "#2563EB"
ACCENT_HOVER = "#1D4ED8"
ACCENT_SOFT = "#EFF6FF"


def light_theme() -> gr.themes.Base:
    return gr.themes.Base(
        primary_hue=gr.themes.colors.blue,
        neutral_hue=gr.themes.colors.slate,
        font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"],
        radius_size=gr.themes.sizes.radius_lg,
    ).set(
        body_background_fill=PAGE,
        body_text_color=TEXT,
        body_text_color_subdued=TEXT_SECONDARY,
        background_fill_primary=SURFACE,
        background_fill_secondary=PAGE,
        block_background_fill="transparent",
        block_border_width="0px",
        block_shadow="none",
        block_padding="0px",
        block_label_text_color=TEXT_SECONDARY,
        block_label_text_size="13px",
        block_label_text_weight="500",
        border_color_primary=BORDER,
        input_background_fill=SURFACE,
        input_border_color=BORDER_STRONG,
        input_border_color_focus=ACCENT,
        input_border_width="1px",
        input_radius="12px",
        input_shadow="none",
        input_shadow_focus=f"0 0 0 2px {SURFACE}, 0 0 0 4px {ACCENT}",
        input_placeholder_color=TEXT_MUTED,
        button_primary_background_fill=ACCENT,
        button_primary_background_fill_hover=ACCENT_HOVER,
        button_primary_text_color=SURFACE,
        button_primary_border_color=ACCENT,
        button_secondary_background_fill=SURFACE,
        button_secondary_background_fill_hover=SUBTLE,
        button_secondary_text_color=TEXT,
        button_secondary_border_color=BORDER,
        button_large_radius="12px",
        button_small_radius="999px",
        layout_gap="0px",
        color_accent_soft=ACCENT_SOFT,
    )
