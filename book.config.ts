// What this book tells bookkit (the engine in ../bookkit; its README documents every key).
// The structure of each edition is <lang>/book.yml; this file holds the rest.

import { defineBook } from "bookkit/config.ts";

export default defineBook({
  bookkit: "e201417dd20fb85e03b1f581004f4d21bc353d7f",
  stylesheet: "src/styles/book.css",
  cover: "src/cover.ts",
  client: "src/client/book.ts",
  // This book's chapters have no briefs.
  checks: { brief: false },
  // Pages carry no canonical link, as before the book moved onto bookkit.
  canonical: false,
  // Notation of this book, beside the engine's.
  macros: {
    "\\GP": "\\mathcal{GP}",
    "\\EI": "\\operatorname{EI}",
    "\\PI": "\\operatorname{PI}",
    "\\UCB": "\\operatorname{UCB}",
    "\\EUBO": "\\operatorname{EUBO}",
  },
  // The two figures `bookkit large` opens on a phone: econ-loss-aversion takes
  // pointer input (a tap on the plot sets the loss aversion lambda),
  // acq-improvement does not.
  large: {
    pointer: "en/perspectives/04-economics.html#fig-econ-loss-aversion", param: "lambda",
    plain: "en/bo/02-acquisition-functions.html#fig-acq-improvement",
  },
});
