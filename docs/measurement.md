# How we think about measurement

What this tool measures, how far to trust it, and what published work suggests we do next. The reference-set numbers come from one person's photos, so treat them as a worked example, not as norms. Millimetres are estimates: they assume an average iris 11.7 mm wide, so ratios between the two eyes are safer than absolute distances. This is a home tracking tool, not a medical device.

## Summary

- Published photo methods for abduction measure how far the iris moves away from the **inner** corner of the eye. They then compare the two eyes.
- Our sideways mode measures the thin strip of white left at the **outer** corner. That strip is only a few pixels wide, so small errors matter a lot.
- A mild weakness is close to the limit of what either method can track. Repeat shots need to agree within about 3-5%.
- A change between two single sideways shots needs to be about 0.9 points before it is likely to be real. For averages of three shots it is about 0.5.
- The inner-corner method looks promising on our photos, but the current inner-corner landmark is not good enough for it yet.

## What published work does

**Distance moved, from the inner corner.** Zhou et al. [1] define *absolute abduction* as the distance from the medial (inner) canthus to the nasal limbus (the near edge of the iris) in full abduction, minus the same distance looking straight ahead. The camera was 1 m away at eye level, the head was straight and still, and patients were urged to make their utmost effort. Pixels were converted to millimetres from the corneal diameter (11.83 mm for men, 11.59 mm for women) and the distance between the canthi.

**Comparison with the other eye.** The same paper, citing Holmes et al. [2], defines *relative abduction* as the affected eye's absolute abduction divided by the other eye's. Its unaffected eyes averaged about 10 mm with a standard deviation of about 2.4 mm. People differ that much, so a person's own other eye is a better reference than a population average. This assumes the other eye is healthy.

**Reliability.** In a study of 23 people with sixth nerve palsy and 3 controls [2], photographs taken by two examiners agreed closely (intraclass correlation 0.98 for absolute and 0.97 for relative abduction). Both followed the clinical 0 to -5 grade (Spearman -0.96). For comparison, two examiners using a ruler on the limbus test differed by up to 4 mm in 95% of cases [3]. In Graves' orbitopathy, photographic angles followed clinical grades only weakly for abduction (Spearman -0.32), and better for upward gaze (-0.53 to -0.63) [4]. In 104 healthy adults aged 20 to 40, a photographic limbus test put full abduction at 46.4° on average [6].

**Mild weakness is hard to see in a group.** The Graves' study [4] measured these abduction angles:

| Clinical grade | Average abduction | Standard deviation | Number measured |
| --- | --- | --- | --- |
| Normal | 46.9° | 8.0° | 18 |
| -1 to -2 | 42.1° | 9.2° | 52 |
| -3 to -4 | 31.3° | 15.1° | 14 |

Normal and -1 to -2 were not significantly different (p = 0.16); -3 to -4 differed from both. People varied by more than the mild group's average loss of about 5°. Comparing one person's two eyes over time avoids much of that variation, but the change must still exceed the error between repeat shots. The study did not report that error.

Those agreement scores are flattering for tracking one person. They rise when the people studied range from mild to severe, even if small differences can't be told apart. To judge a change in one person, use the repeatability figures [below](#when-is-a-change-real) instead.

**What we did not find.** We found no accepted minimum number of pixels for this measurement, and no normal values for how much lateral white a healthy eye shows in full abduction. We could not read the face-photo quality standards (ISO/IEC 29794-5, ICAO) closely enough to quote their limits.

## Our three questions

### How few pixels is too few?

Judge it by how far one pixel moves the result:

| Sideways mode | Photo Booth | iPhone Camera app |
| --- | --- | --- |
| Iris radius (median) | 27 px | 41.5 px |
| Millimetres per pixel | 0.22 | 0.14 |
| Score change per pixel | 0.25 | 0.16 |
| Smallest gap accepted (2 px) | 0.51 points | 0.33 points |

A typical sideways gap is about 5 Photo Booth pixels. Movement of about 10 mm from the inner corner would be roughly 45 pixels, so a one-pixel error is about nine times smaller *as a share of the measurement*. Pixels are not the only source of error, though; see below.

### Symmetry or absolute value?

Report both, and lead with the comparison between the eyes once each eye can be measured reliably. Sideways scores are not ready for that: at head turns up to 40°, repeat shots of the left eye vary about twice as much as those of the right (standard deviation 0.67 against 0.32). The inner-corner method hasn't been tested for this yet.

Comparing the eyes also doesn't cancel everything. Each eye's outward gaze is a separate photo, so effort and head position can differ. Alternating right and left, with rests, spreads tiredness across both.

### Gaze and pose?

Control them when taking the photo. Keep the head position the same, look as far as possible, and take repeats. A simple correction of sideways scores for head turn did not reduce the scatter in our photos (right eye 0.32 before, 0.37 after).

## When is a change real?

The repeatability coefficient is $2.77 \times \text{SD}$ ($1.96 \times \sqrt{2} \times \text{SD}$), where SD is the pooled within-day standard deviation of repeat measurements on the same person. 95% of differences between two repeats should fall below it [5]. We treat a smaller change as indistinguishable from noise.

Because $2.77$ already accounts for both sides of a two-reading comparison, comparing two independent averages of $n$ shots divides by $\sqrt{n}$ (for $n = 3$, $2.77 \times \text{SD} / \sqrt{3}$).

In sideways mode at head turns up to 40° (calibrated against a single `STRAIGHT` reference photo at ~0.86 mm per point):

| Comparing | Right eye (26 shots, 9 repeat days, SD 0.32) | Left eye (18 shots, 5 repeat days, SD 0.67) |
| --- | --- | --- |
| Two single shots | about 0.9 points (0.8 mm) | about 1.8 points (1.6 mm) |
| Two averages of three shots | about 0.5 points (0.4 mm) | about 1.1 points (0.9 mm) |

The second row assumes the errors in the three shots are independent and that daily values are arithmetic means. Shots taken seconds apart may share pose or fatigue errors, and every calibrated score shares any error in the single `STRAIGHT` baseline, so these limits are a best case. These figures were calculated with the fix for false zeros in [#49](https://github.com/prb/eye-duction/pull/49).

### What the trend intervals include

The confidence bands and projected-date intervals on timeline charts and CLI summaries reflect only the scatter of the plotted scores:

- **Linear and segmented recovery fits (`linear`, `exp-decay`, `hinge-linear`) and `auto` projected dates:** reflect variation of the plotted daily points around the fitted curve; they do not propagate the repeatability limits above or weight by shot count.
- **GP bands (`gp`, `auto`):** add pooled within-day variance (`pooled_var / n`) across multi-shot days, which is exact for a daily `mean` under independent shots but only an approximation for `median` and for `best2` (an order statistic drawn from a subset of shots). `auto` adds it to the bands only; its projected date comes from the recovery fit, which does not.
- **Excluded from every model:** calibration-reference error, systematic head-pose drift between days, and correlation among repeat shots taken in the same sitting. Treat plotted intervals as conditional on the recorded scores, not as full uncertainty on true anatomical change.

Display tables round scores to one decimal to match measurement resolution. `measurements.csv` keeps extra decimal places for downstream calculations; those trailing digits are not meaningful on their own.

## How small a weakness can we see?

A mild weakness leaves little to measure. Losing about 12% of full abduction (roughly half a step on a 0 to -4 clinical scale, if each step is about a quarter of the range) would be about 6°. Our globe model puts that at:

- about 1.1-1.2 mm of movement at the inner corner
- about 0.9 mm of sideways gap, with the head turned 30°

Averages of three sideways shots need to differ by about 0.4 mm. At best, that separates "mildly weak" from "fully recovered", with hardly any steps between.

For the inner-corner method, what matters is how closely repeat shots agree. With three shots in each direction:

| Spread between repeat shots (standard deviation) | Smallest real change in one eye as a percentage of the other |
| --- | --- |
| 13% | 28 points |
| 8% | 18 points |
| 5% | 11 points |
| 3% | 7 points |

The first three shots measured this way spread by 13%, with head turns from -14° to 10°. **The target is 3-5%.** Keeping the head still is probably the biggest gain, followed by more shots: six in each direction lowers these figures by about 30%. The table ignores error in the straight-ahead shots, so it is a best case.

## First look at the inner-corner method

We tried the published measurement on existing frontal photos, using the current `--mode axial` landmarks:

| | Right eye | Left eye |
| --- | --- | --- |
| Looking straight: inner corner to iris edge | 11.3 mm | 9.7 mm |
| Standard deviation of that distance (13 photos) | 0.86 mm | 0.56 mm |
| Movement at full abduction | 7.9-8.5 mm (3 photos) | 9.6-11.6 mm (4 photos) |

This is encouraging, but **these are not yet measurements to rely on**:

- **The inner-corner marker drifts.** It is usually the unrefined MediaPipe landmark. Against hand marks on 18 eye views from four sittings, it is typically 0.9 mm off and up to 2.1 mm.
- **The iris edge is mostly sound.** An iris turned away from the camera looks like a narrow ellipse, so the fitted circle often looks too small. Its nose-side edge is still typically within 0.2 mm of the hand marks, with one miss of 1.1 mm.
- **The baseline is noisy.** In millimetres, its spread is larger than the spread of the sideways gap (about 0.3 mm). The advantage is only that it is a small share of a much larger movement: roughly 6-10%, against about a quarter of a typical gap.

Both landmarks are easy to see by eye in these photos, so the problem is in our detection and looks fixable. The hand marks come from one reader who knew the dates.

## Roundness, distance and head turn

The eye is a ball, so a photo does not show rotation evenly. We estimated the size of each effect with a simple model: a 12 mm radius globe, an 11.7 mm iris, and an inner corner about 5 mm in front of the globe's centre. These are calculated values, not measurements. The corner depth is an assumption: if the corner is nearer the globe's centre, head turns cause larger errors than shown for 5 mm.

**Roundness favours the inner edge of the iris.** That edge stays near the front of the ball as the eye turns outward, so it moves almost evenly. The outer edge rolls out of sight:

| Eye turned outward | Inner edge, movement per degree | Outer edge, head straight | Outer edge, head turned 30° |
| --- | --- | --- | --- |
| 30° | 0.21 mm | 0.11 mm | 0.18 mm |
| 40° | 0.21 mm | 0.07 mm | 0.16 mm |
| 50° | 0.20 mm | 0.04 mm | 0.14 mm |

This is also why sideways mode needs the head turned: facing the camera, the outer edge barely moves near full abduction. The iris itself narrows to about 71% of its width at 45°, so its width in far gaze must not be used as the scale.

**Other effects on a 9 mm movement at 45°:**

| Effect | Approximate error | What to do |
| --- | --- | --- |
| Head turned 5° between the straight and far shots | 0.4-0.6 mm (up to about 1 mm if the corner sits deeper) | Keep the head still; check the pose difference between shots |
| Looking at a nearby camera for the straight shot (both eyes turn in) | +0.7 mm at 50 cm, +0.3 mm at 1 m | Look at something far away, just above the camera |
| Head shifted 20 mm sideways between shots | 0.3 mm | Keep the head still |
| Camera at 50 cm instead of very far away | +0.3 mm | Use the same distance every time |

So parallax from camera distance is small and mostly constant. Small head turns matter more. Moving the camera from 50 cm to 1 m would remove very little error, but would halve the pixels across the iris, so staying close at a consistent distance is the better trade.

## References

1. Zhou Z, et al. A deep learning-based image analysis for assessing the extent of abduction in abducens nerve palsy patients before and after strabismus surgery. *Adv Ophthalmol Pract Res.* 2024;4(4):202-208. [PMC11526073](https://pmc.ncbi.nlm.nih.gov/articles/PMC11526073/)
2. Holmes JM, Hohberger GG, Leske DA. Photographic and clinical techniques for outcome assessment in sixth nerve palsy. *Ophthalmology.* 2001;108(7):1300-1307. [PubMed 11425691](https://pubmed.ncbi.nlm.nih.gov/11425691/) (abstract only)
3. Kupersmith MJ, Fazzone HE. Comparing ocular muscle limitation tests for clinical trial use. *Arch Ophthalmol.* 2004;122:347-348. [PubMed 15006847](https://pubmed.ncbi.nlm.nih.gov/15006847/) (abstract only)
4. Leite CA, Pereira TS, Chiang J, Pieroni Gonçalves AC, Monteiro MLR. Evaluation of ocular versions in Graves' orbitopathy: correlation between the qualitative clinical method and the quantitative photographic method. *J Ophthalmol.* 2020;2020:9758153. [PMC7422460](https://pmc.ncbi.nlm.nih.gov/articles/PMC7422460/)
5. Gerke O, et al. How to assess intra- and inter-observer agreement with quantitative PET using variance component analysis. *BMC Med Imaging.* 2016. [PMC5031256](https://pmc.ncbi.nlm.nih.gov/articles/PMC5031256)
6. Lim HW, et al. Clinical measurement of the angle of ocular movements in the nine cardinal positions of gaze. *Ophthalmology.* 2014;121(4):870-876. [PubMed 24412281](https://pubmed.ncbi.nlm.nih.gov/24412281/) (abstract only)
