# Third-party notices

## MIT-LCP/mimic-code

Two SQL files in `dataset/sql/` are adapted from the
[mimic-code](https://github.com/MIT-LCP/mimic-code) repository.

- Source: https://github.com/MIT-LCP/mimic-code
- Commit copied from: `773b417`
- License: MIT

### Files adapted from mimic-code

| File in this repo | Derived from (path in mimic-code) |
|---|---|
| `dataset/sql/icustay_detail.sql` | `mimic-iv/concepts/demographics/icustay_detail.sql` |
| `dataset/sql/drips.sql` | `mimic-iv/concepts/medication/vasoactive_agent.sql` |
| | `mimic-iv/concepts/medication/{dobutamine, dopamine, epinephrine, milrinone, norepinephrine, phenylephrine, vasopressin}.sql` |

`dataset/sql/diagnoses.sql` and `dataset/sql/labs.sql` are not derived from mimic-code.

Changes made after the initial import are recorded in this repository's git history.

### License text

```
MIT License

Copyright (c) 2019 MIT Laboratory for Computational Physiology

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
