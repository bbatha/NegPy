from dataclasses import dataclass

# Fuji X-T5 PIXEL SHIFT MULTI SHOT burst length -- the shape asset discovery
# chunks folders into when grouping pixel-shift bursts.
PIXELSHIFT_BURST_SIZE = 20


@dataclass(frozen=True)
class PixelShiftConfig:
    """Sub-pixel-shifted burst combine: reconstruct a source frame from a burst of
    slightly shifted RAW captures (a Fujifilm IBIS pixel-shift burst — only the
    X-T5 has been tested) by drizzling each frame's *real* CFA photosite samples
    onto the native grid, instead of demosaic-interpolating a single frame.

    Two capture shapes, selected by `mode`:
      "white" — one broadband burst; every photosite is lit each frame, so the
                burst alone reconstructs full-res RGB. `burst_paths` holds the
                extra frames; frame 0 is the asset's own file (like the RGB-scan
                triplet's red exposure).
      "rgb"   — three narrowband (LED) bursts, one per channel; each burst only
                lights its own CFA positions, so each burst reconstructs one
                channel plane. `burst_paths` is the extra frames of the *red*
                burst (frame 0 = the asset's own file); `green_paths`/`blue_paths`
                are the green/blue bursts in full (their own frame 0 first).
    """

    active: bool = False
    mode: str = "white"  # "white" | "rgb"
    burst_paths: str = ""  # semicolon-joined extra frames of the primary/red burst
    green_paths: str = ""  # semicolon-joined green burst frames (rgb mode)
    blue_paths: str = ""  # semicolon-joined blue burst frames (rgb mode)
