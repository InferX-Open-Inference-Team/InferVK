# DESIGN.md — InferVK landing page

Direction:   a single centred screen. A square mark, one tagline, two links. Everything
             else is deliberate whitespace — no nav, no sections, no product window.
Mode/dials:  Persuade · Expression 2 / Density 1 / Motion 0
Impact:      1 quiet — the page says one thing and gets out of the way
Reference:   the supplied square mark (`ivks-square.svg`: crimson #ac162c VK on ink #07121d),
             and the earlier wordmark palette. The studio detail belongs in the web UI, not here.
Palette:     canvas #ffffff / ink #141414 / ink-2 #5b5b5b / border #d8d8d8
             accent #ac162c (hover #8c1122) / on-accent #ffffff
             dark theme: #101010 canvas / #f2f2f2 ink / #ef6b7d accent / #1b0a0c on-accent
Type:        Inter Tight 400–700 self-hosted; tagline clamp 26→42px at −0.025em, weight 600.
             JetBrains Mono self-hosted, reserved for future use. One visible family on the page.
Shape:       mark 88×88 with 8px radius; buttons 46px tall, 8px radius, 1px hairline border;
             theme toggle 38px circle, top-right, unobtrusive.
Density:     one flex column, 30px gap, 64px padding; tagline max 34ch (renders as two lines
             on desktop, three on mobile). No scroll on a normal viewport.
Asset rule:  the only image is the supplied square SVG logo. No screenshots, stock art,
             invented metrics or testimonials. Buttons go to GitHub Releases (Download) and
             the README build section (Build).
Signature:   the restraint itself — a centred mark over a single sentence, with the page's
             entire remaining area left empty.

## Content contract

- Exactly one `<h1>`: "Diffusion, audio and language models on one Vulkan engine."
- Exactly two links, labelled **Download** and **Build** — nothing else in `<main>`.
- No navigation, no footer, no long-form copy. Whitespace is a feature, not a gap to fill.
