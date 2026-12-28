#let report(title, subtitle, body) = {
  set document(title: title, author: "Cem Alpaslan")
  set page(paper: "a4", margin: 2.3cm, numbering: "1")
  set text(font: "New Computer Modern", size: 10.5pt, lang: "en")
  set par(justify: true)
  set heading(numbering: "1.")
  show heading: set block(above: 1.3em, below: 0.7em)
  set table(stroke: 0.5pt + luma(190), inset: 6pt)
  align(center)[
    #text(17pt, weight: "bold")[#title] \
    #v(0.1em)
    #text(11pt)[#subtitle] \
    #v(0.1em)
    Cem Alpaslan
  ]
  v(0.8em)
  body
}
