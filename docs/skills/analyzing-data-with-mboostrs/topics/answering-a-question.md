# An analysis that answers a person's question

The product is what the reader understands and can defend afterwards. The
models are how you get there. This topic orders the work; "intelligent-use"
covers the modelling inside step 4, "comparing-factors", "figures" and
"writing-the-report" cover what comes out of it.

## 1. Write the question, the reader and the decision

Write three sentences before opening the data: the question in the reader's
words, what the reader may do differently after reading, and what they
already believe. The third sentence tells you which results need the most
support: a result that contradicts the reader needs its evidence laid out.

Turn the question into quantities. "Which factors matter?" can mean the
largest difference between two people, the largest share of cases in the
population, or the largest change someone could bring about. These rank
factors differently. Choose, say which, and answer more than one if the
reader needs it.

## 2. Learn the data well enough to teach it

Follow "before-the-first-fit", and collect material for the reader as you go:

- who collected the data, why, when, from whom, and who was left out;
- one real or invented record, read aloud: "a woman of 52, measured three
  times, who reports two drinks a week";
- how each important column was measured, and how wrong it can be. One day's
  recalled meals and three readings from a machine deserve different trust;
- the number of rows at each step from the source file to the analysis;
- missing values: how many, for whom, and what that could do to the answer.

Look for how the data arose: heaps at round numbers, ceilings, codes such as
777, one site that records differently. Each is something the reader needs or
something that would mislead you.

## 3. Show the answer in the raw data first

Plot the outcome, then the outcome against each main factor, before fitting.
Write down what you see and what else could produce it. If the pattern is
visible here, the reader can see it too, and the model only has to say how
much of it survives comparison. If the model shows what the raw data do not,
explain which adjustment uncovers it.

## 4. Let each step answer the doubt the last one raised

Write the analysis as a chain: a question, the one output that answers it, a
decision with its number, and the doubt that remains. For example: older shops
sell more; are they in larger towns? Compare within town size; the gap halves;
is the rest due to floor area? The chain is also the outline of the report's
method section.

Use a model only when a comparison needs one, and the simplest that makes it.
For each adjustment, know what is being held equal and why. A variable that
lies on the path from the factor to the outcome changes the question when held
equal: comparing pay at equal job grade removes any effect that works through
promotion. Read "causal-roles" when unsure.

## 5. Try to break each finding

For each finding you intend to report, list the two or three choices that
could have made it: a cutoff, an exclusion, a coding, a set of adjustments, a
model form. Change each one and record the result, including the ones that
weaken the finding. Where possible, repeat the finding on data that did not
produce it: reserved rows, another year, another site.

Then grade it:

| Grade | Evidence |
|---|---|
| Solid | visible in the raw data, survives every choice tried, enough rows |
| Probable | the direction survives, the size depends on a choice you can name |
| Tentative | rests on one choice, few rows, or a weak measurement |
| Unanswered | the data cannot tell; say what data could |

A wide range that includes zero belongs in the last two rows. It says the
data could not measure the link, and the size of the range says how large a
link could have been missed.

## 6. Choose what to tell

Keep the three to five findings that bear on the decision. For each, write
the sentence you would say aloud to the reader, then the strongest objection a
sceptical reader would raise, then your answer to it. If you have no answer,
lower the grade. Put the other findings in an appendix, or, if there is no
room, name them in a line and say that they were left unexplained for space.

## Before writing, check

- Can every number be traced to a script and its printed output?
- Has every number been compared with a known figure, or with a simple count?
- Would a second analyst with the same data make the same choices? Where they
  might differ, does the report show both results?
- Have you spent the effort the question deserves? A first pass finds the
  obvious patterns; steps 4 and 5 are where the insight and the trust come from.
