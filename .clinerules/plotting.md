# Readable plotting standard

- Use src.lib.plots.readable_panel for analysis figures: fixed 180 x 200 mm,
  one square panel, constrained layout, suitable for A4 with 15 mm margins.
- Use 18 pt ticks, axis labels, annotations and legends; bold 20 pt titles.
  At 180 mm width, these correspond to 3.53% and 3.92% of figure width.
  These are practical defaults, not a universal optimum for every display.
- Keep figure size and fonts constant across an analysis. Split plots into
  separate pages rather than shrinking text or increasing figure dimensions.
  At most six two-line strata per page (MAX_STRATA_PER_PAGE).
- Prefer short titles and labels. Put detailed counts and memberships in tables.
  Use a figure-level legend when an axes legend would obscure observations.
- Use unit-aware labels with units in brackets, a colorblind palette, and
  x limits equal to the observed data range (shared across paginated plots).
- Use the shared helper, not notebook-specific rcParams, figsize or font sizes.
  Existing subplots supports specialized layouts with at most two columns.
- Display/export at native size. Viewer or document scaling changes apparent
  text size. Do not use tight cropping that changes the prescribed page size.
- Optional SVG, PDF and PNG exports must preserve the same physical dimensions.