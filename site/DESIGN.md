# DESIGN.md — InferVK project site

Direction:   the original Fluent-shaped product page, unchanged below the fold. Only the first
             screen was rebuilt: a square mark and one statement, centred in open space.
Mode/dials:  Persuade · Expression 3 / Density 3 / Motion 1
Impact:      2 signature — the first screen is a quiet pause; the product window below is the moment
Reference:   the supplied square mark (`assets/ivks-square.svg`: crimson #ac162c VK on ink #07121d),
             the earlier wordmark for the nav, and `webui/DESIGN.md` for the studio's cool accent.
Palette:     canvas #ffffff / band #f6f6f5 / surface #ffffff
             text #1b1b1b · text-2 #5b5b5b · text-3 #6d6d6d
             border #e6e6e6 · border-strong #d2d2d2 · control-border #8f8f8f
             accent #ac162c (hover #8c1122, soft #fbf1f2) · on-accent #ffffff
             dark theme: #1b1b1b canvas / #242424 band / #292929 surface / #f2f2f2 text / #ef6b7d accent
             technical surface (both themes): #0d1116 / #12181e / #212a32
Type:        Inter Tight 400/500/600 self-hosted; display clamp 34→56px at −0.026em, h2 clamp 28→40px,
             h3 20px, body 16px/1.6; JetBrains Mono 400/500 at 13px for commands and measurements.
Shape:       square mark 80×80 (64 on mobile), 10px radius; controls 4px, cards 8px, studio 10px;
             1px hairlines, one soft shadow on cards and the studio window.
Density:     nav 60px; first screen min-height calc(100svh − nav), content grid-centred; below it
             the original section rhythm — section padding 96/56, content 1160px, gutter clamp(20px,4vw,40px).
Asset rule:  the square SVG is the only image on the first screen; the studio window below shows one
             real run (dusk lighthouse, 640×640, 22 steps, 4.6 s/step) with its own tEXt block.
             No stock, no invented logos, metrics or testimonials.
Signature:   the contrast between the two: a near-empty first screen that hands off to the dense,
             technical product surface on scroll. Both are static; no motion.

## Structure contract

- `<section class="hero">` — exactly one screen: square mark, one `<h1>` tagline, one lede,
  two links (Download / Build), one note. Everything centred; the rest is whitespace.
- The nav, the studio window, and every data/document section below the hero are preserved verbatim —
  the first-screen change does not remove any of the original content.
