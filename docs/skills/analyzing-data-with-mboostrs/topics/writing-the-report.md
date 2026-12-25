# A report that a person can follow and check

A reader believes a finding when they can follow it from the data to the
number. State results together with the way they were reached. Plan the
analysis with "answering-a-question", and use "figures" and
"comparing-factors" for the parts they cover.

## The order

1. **Summary, half a page.** The question, the three to five findings with
   their sizes and grades, and what they mean for the decision. Someone who
   stops here has the right message, including how sure to be.
2. **The data.** Who collected them, when, how, and who is missing. One
   example record explained. A table of the columns used: meaning, unit, how
   measured, share missing, recoding. A diagram of how rows were selected.
   The distribution of the outcome with the cutoffs used later.
3. **What the data show before any model.** The main relations as observed.
4. **How the comparisons were made.** One step at a time: the question, what
   was done, a worked example with numbers from this data, and the choice that
   could have gone another way.
5. **The findings**, one section each, in the form below.
6. **What did not hold, and what the data cannot say.**
7. **What it means for the decision**, with each suggestion tied to a finding.
8. **Appendix.** Equations, tables, software and versions, scripts.

Let the length follow from this. A summary serves the reader with two
minutes; the body serves the one who has to defend the conclusion.

When space is limited, explain in full the findings that fit, and tell the
reader that there are more. Name each remaining finding in a line, with its
grade, and say that space did not allow its explanation: "We also found
differences by region and by income (both probable). There was no room to
explain them here; ask for the longer version." Never shorten an explanation
to fit another finding in, and never leave a finding out without saying so.

## One finding

Give each finding the same parts, in connected prose:

- the claim, in one sentence with its size and unit;
- the raw data behind it, as a chart or a small table;
- the comparison that supports it, and what was held equal;
- what the comparison changed: "8 before, 5 after comparing people of the
  same age, because the first group is older";
- the range, and the number of rows on each side;
- the checks, including any that moved the result;
- the grade, and the reason for it;
- what a reader could wrongly conclude.

## Explain the method by using it

Explain a method where it is first needed, through one case the reader can
recompute. For a weighted average: "This person stands for 21,000 adults and
that one for 9,000, so the first counts more than twice as much." For an
adjusted comparison: show the gap within each of three age bands, then the
average of the three, and say that the model does the same for many
characteristics at once. For a range: say what would vary if the data were
collected again.

Then write the model as an equation, and say under it what each term is in
the reader's words. Someone who can read the equation gets the exact model,
and someone who cannot loses nothing.

## Show the choices

List the choices that could change an answer in one table, and refer to it:

| Choice | What we did | Alternative | Finding with ours | With the alternative |
|---|---|---|---|---|
| missing income | left those rows out | filled in from other answers | +5.1 | +4.8 |

Include the choices that matter most to the result, and any that made it
weaker. A table in which nothing moves was usually filled with choices that
could not matter.

## Words

- Give sizes in units the reader uses, with something to compare them to:
  "5 points, about the difference between people ten years apart in age".
- Give counts with a base: "19 of every 100 adults, about 49 million".
- Say "goes with" or "is higher among" for a comparison. Keep "leads to",
  "reduces" and "effect" for designs that support a cause.
- Define a term at first use, and use one word for one thing throughout.
- Write "we found no clear link, and the data could have missed one as large
  as 3 points". "No effect" claims more than that.
- Rank two factors only after comparing them on equal terms.

## Before handing it over

Read it as someone who never saw the work.

- Does each number match the script output? Check them one by one.
- Do the text, the charts and the summary give the same numbers?
- After each paragraph, could the reader ask "how do you know?" or "compared
  with what?" Answer it there.
- Cover the text and read only the figures and their titles. Is the story
  still right?
- Name the finding you would bet least on. Does the report say so?

Then have it checked by someone who tries to prove it wrong: recompute the
main numbers from the raw data with separate code, repeat them on data the
analysis never used, and write down what each chart would make a reader
conclude, including any ranking it implies. Another AI model's approval, or a
preference between two reports, is weak evidence. Such a reader tends to
reward fluent text and confident numbers, and can pass a report whose figures
are each correct and whose message is wrong. Ask it for errors, with the
computation that shows each one.

The record for the next analyst (formula, folds, seeds, failed fits) is a
separate document: "closing-the-analysis".
