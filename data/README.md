# data/

| File | What it is |
|---|---|
| `ground_truth.csv` | The 50 questions and reference answers, as given. This is the benchmark's input |
| `_ground_truth_normalized.csv` | A generated audit copy: the same rows with lowercase column names and each question's `question_id`. Not an input |

Both CSVs are checked by `../SHA256SUMS`, and `ground_truth.csv` is kept byte for byte as it
was when the benchmark ran. This note sits beside them, not inside them, so that neither file
changes.

## Columns of `ground_truth.csv`

| Column | Contents |
|---|---|
| `Standard` | The Next Generation Science Standards (NGSS)\* high-school performance expectation that the question targets, written without its `HS-` prefix. `PS2-1` means HS-PS2-1. There are 10 questions for each of PS2-1 to PS2-5 |
| `NGSS Standard` | The text of that performance expectation, quoted from the NGSS. It is filled on only 6 rows and blank on the other 44 (see below) |
| `Qtype` | Question type: `vocab`, `conceptual` or `applied` |
| `Question` | The question sent to each model |
| `Answer` | The human-written reference answer, shown only to the judge model |

## Quoted NGSS text

The `NGSS Standard` column quotes the statements of five NGSS performance expectations. The
column is filled only on the first row of each standard's block, and on one extra row for
HS-PS2-3, as if copied from merged spreadsheet cells. Row numbers are as shown in a spreadsheet,
where row 1 is the header.

| Code | Rows | Performance expectation, as quoted |
|---|---|---|
| HS-PS2-1 | 2 | Analyze data to support the claim that Newton’s second law of motion describes the mathematical relationship among the net force on a macroscopic object, its mass, and its acceleration. |
| HS-PS2-2 | 12 | Use mathematical representations to support the claim that the total momentum of a system of objects is conserved when there is no net force on the system. |
| HS-PS2-3 | 22, 28 | Apply scientific and engineering ideas to design, evaluate, and refine a device that minimizes the force on a macroscopic object during a collision. |
| HS-PS2-4 | 32 | Use mathematical representations of Newton’s Law of Gravitation and Coulomb’s Law to describe and predict the gravitational and electrostatic forces between objects. |
| HS-PS2-5 | 42 | Plan and conduct an investigation to provide evidence that an electric current can produce a magnetic field and that a changing magnetic field can produce an electric current. |

On 2026-12-28 the HS-PS2-1, -2, -4 and -5 statements matched the HS-PS2 page on
nextgenscience.org character for character. HS-PS2-3 is quoted with the wording "Apply
**scientific** and engineering ideas…", which many published copies of the standard use. The
nextgenscience.org page reads "Apply **science** and engineering ideas…" and ends with an
asterisk, which the NGSS uses to mark performance expectations that integrate engineering. The
text is left as given, because the questions were written and graded against it.

The same text is copied into the `ngss_standard` column of `_ground_truth_normalized.csv` and of
every file derived from it in `results/`, `reports/` and `old judging schema/`.

## Citation

The performance expectations, their codes and their quoted text come from:

> NGSS Lead States. (2013). *Next Generation Science Standards: For States, By States*.
> Washington, DC: The National Academies Press. https://doi.org/10.17226/18290

```bibtex
@book{ngss2013,
  author    = {{NGSS Lead States}},
  title     = {Next Generation Science Standards: For States, By States},
  publisher = {The National Academies Press},
  address   = {Washington, DC},
  year      = {2013},
  doi       = {10.17226/18290}
}
```

The NGSS trademarks-and-copyright page at nextgenscience.org states that the copyright to the
standards is held by the National Academies Press. Its public license lets states, districts,
schools, teachers and non-profit education entities copy and reproduce the standards without
permission. The quoted NGSS text is not covered by this repository's CC BY 4.0 data license; see
[`../LICENSE-DATA.md`](../LICENSE-DATA.md).

---

\* NGSS is a registered trademark of WestEd. Neither WestEd nor the lead states and partners that
developed the Next Generation Science Standards were involved in the production of this product,
and do not endorse it.
