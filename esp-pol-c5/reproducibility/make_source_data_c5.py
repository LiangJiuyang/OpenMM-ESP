"""Make the reader workbook from the same inputs as the vector plots."""
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter
import numpy as np
from pathlib import Path
from audit_c5 import (refinement, scan_choices, fft_decomposition, matched_results, screen_data, omissions, DIR, A, H, R, SETS, MET, read, err, sub, cost, records, sweep, diff_stats, energy)
from make_figures_c5 import protein_weights, geometry, distribution, diffusion, appblocks, load, select, window_four, tap_sets
import hashlib, csv

def scalar(v):
    if isinstance(v,np.generic): v=v.item()
    if isinstance(v,str):
        try: return float(v)
        except ValueError: pass
    return v
def tab(name,header,rows):
    ws=book.create_sheet(name)
    ws.append(list(header))
    for row in rows: ws.append([scalar(v) for v in row])
    ws.freeze_panes='B2'
    ws.auto_filter.ref=ws.dimensions
    for col in ws[1]:
        col.font=Font(name='Arial',bold=True,color='FFFFFF')
        col.fill=PatternFill('solid',fgColor='174A70')
        ws.column_dimensions[get_column_letter(col.column)].width=min(max(len(str(col.value))+4,20),60)
    ws.sheet_view.showGridLines=True
def fromcsv(name,rows):
    fields=list(rows[0])
    tab(name,fields,([row[k] for k in fields] for row in rows))
book=Workbook()
book.remove(book.active)
tab('Read me',['Figure or table','Description of quantities and units','Source or calculation'],[
 ['1','A-21k. Bare radial coefficients and assignment weights','A-21k C5 in a–c. The three fits in d–f use identical weights'],
 ['1c','Window weights, derivative and site locations for a shared particle offset.','1c Window gives the five-point fit. 1c Four points gives the continuous four-point design. 1c Sites gives offsets at phase 0.31 and three-dimensional stencil sizes. The half-cell separation is the default difference between the two origins. 1c Origins also gives the aligned four-point sites after adding half a cell per axis.'],
 ['1d and Note S5','One-sided pair-force limits for oxygen pairs, kJ/mol/nm','Numbers are RMS over pairs. See 1d Cutoff jump for each frame and 1d Pooled for all five. The analytic damping term is separate'],
 ['4a–c','Whole-system relative vector RMS, normalized by 0.0001','Largest of five frames for each metric. In 4a the DIIS input is an absolute dipole tolerance in debye. The plotted output error is dimensionless. See Response accuracy and convergence in Methods.'],
 ['4d','Same frames at both cutoffs. The original grid origin uses zero displacement in S5ef Origins.','4d Paired differences lists errors at 1.2 nm, 30 cubed minus those at 0.6 nm, 90 cubed. Fixed means holding the reference dipoles. Solved means recomputing them on each grid. Multiply by 1e5 to obtain plotted values. The upper strip marks coarse_dipole above 1e-4 with a filled triangle.'],
 ['S1g,h and Note S5','Static work test in the entire A-21k water box on 60 cubed at a cutoff of 0.90 nm. Same fixed dipoles for all three scalar profiles.','S1 Work and S1 Work RMS give energies and residuals in kJ/mol per simulation box. Multiply by 1e6 for mJ/mol. Each RMS uses 5 frames and 3 translations. Amplitudes h in nm convert to fm by multiplication by 1e6.'],
 ['4b,c','A-21k initial frames at seven cutoffs','See 4bc Screen and S3 Omit frame. Within means the same-cutoff reference, common means 1.2 nm'],
 ['S4','A-21k timings and new validation configurations','Times are ms per 1 fs step. Throughput in ns/day = 86.4 divided by the mean step time in ms'],
 ['S4a,b','Three blocks, one GPU. Each ratio is a ratio of means','Last row in S4b Ratios compares separately selected cutoffs. Min/max are over three paired ratios'],
 ['S4c,d','Two 100 ps trajectories, five frames each','Maxima over 10 validation frames. Joint refers to the multipole force and direct-channel dipoles'],
 ['S4','Post hoc sensitivity for the same 14 timed settings','S4 Target sensitivity uses initial frames to select. New maximum is descriptive. Blank means no eligible candidate'],
 ['S3','Five original A-21k frames used in the screen','Columns force_only and dipole_only count settings that pass just one of the two tests'],
 ['S3','Pilot timing selects one setting per method per cutoff','See S4 All timings. Margins compare the two shortest pilot times. No pilot times enter final means'],
 ['Table 1','Measurement scope per row of Table 1. Table 1 divides the maximum whole-system relative RMS error over multipole forces and dipoles by 1e-4. The archived GPU screening errors are dimensionless and unscaled. ESP_grid_percent is 100 times the ratio of grid volumes in points. timings_per_method counts separate timings in row 3 and paired blocks in the other rows.','Table 1 Evidence uses the same parameter choices and times as Table 1 A21. The two joint maxima use the original single reference in rows 1–3 and both references in rows 4–8. Rows 7–8 share screening and trajectories. Blank trajectory cells denote no paired trajectory benchmark for that setting.'],
 ['Note S7','Re-evaluation of the four settings passing only one of the two GPU tests at 1e-4.','S7 Borderline pairs links three independent reference choices to each saved frame and both outputs. Blank means no GPU comparison with the 0.90 nm CPU reference. S7 Failure counts reports separate platform and reference counts.'],
 ['Table 1','A-21k comparisons. Each row uses times from one experiment. For implementation controls see Fig. 6e,f and Note S7.','See Table 1 A21. In row 2 the PME error is from H100 PCIe and the ESP error from H200. Paired H100 PCIe timings have no accuracy data. See S7 Same job for errors on the same H200. Rows 4 and 5 share three blocks. Rows 6 and 7 use the second search. Row 8 repeats the selected pair on a second device. P refers to induced pairs'],
 ['S4a','Asterisks denote the smallest GPU grid in the original set','S4a Boundaries. For ESP, first split is the fixed C5 scalar. For PME the split indices are in order of increasing beta'],
 ['S4e,f','Secondary double-precision calculations at ten saved coordinates','S4ef Static checks uses the Gaussian reference at 0.9 nm. Blank GPU errors indicate no corresponding measurement on those frames'],
 ['4e,f','Shared cutoffs, 14 timed settings. See 4ef Grids and steps and 4ef Equal fractions.','Grid points use N cubed. Ratio is mean PME time divided by mean ESP time. The equal fractions are a retrospective subset.'],
 ['Note S7','5 Matched profiles compares the shortest formal mean per method at each shared cutoff in the second search.','Separate operation intervals are in ms. Positive differences indicate longer times for PME. Later errors use independent CPU calculations.'],
 ['4d, S5f and Note S5','Change the mesh origin at fixed pair geometry','S5ef Origins gives grid offsets in units of L/180. The paired differences subtract the 90-cubed error from the 30-cubed one'],
 ['S3f','Changing only the induced–induced stencil','Initial errors in S3f Stencils use the rank-weighted split. S3f Recheck also includes the charge-only fit with physical quadrupoles retained'],
 ['S3e','Effect of filtering by the pilot ranking','S3 Pilot sensitivity. Both pilot sets use the same 1000-step records. Formal means are separate. No new configurations enter selection'],
 ['S3','All lengths in nm, times in ps unless labeled ms','alpha_rc is dimensionless. ESP uses the same C5 coefficients with each cutoff'],
 ['S2e','Failures out of five, bounded after reference refinement','The counts in S2e Leave frames refer to PME 84 and ESP 72. See Scan bounds for all frames'],
 ['4a','Same ESP water box at two meshes and solver tolerances','See 4a Counterexamples including the separate HIPPO example at 6e-5'],
 ['S2f','Fastest mean for one, two or three requirements','See S2f Requirements. Blank means no eligible setting for at least one method'],
 ['S9b','The last row uses net force per water over the whole H-21k box. All preceding rows compare total atomic forces.','Use the maximum molecular_force for ESP in S8 Rigid water'],
 ['4a','Bounds on normalized change between solver outputs at 1e-4 and 1e-6','Symmetric denominator, formula in Supplementary Note S7'],
 ['S2f','Timing control is the 147^3 PME measurement in each block','Normalized choices use arithmetic means of within-block time ratios'],
 ['S2f','Target intervals include the lower endpoint','Each upper endpoint is the next distinct target. Blank cells indicate no eligible setting'],
 ['Note S7 and S8','S7 H171 references gives ratios of vector norms and changes between three reference levels. The earlier reference X supplies the denominator.','S8 Large water bounds combines scalar errors against R2 with the measured reference changes. The bounds apply to replacement of R2 by X at fixed outputs. The eightfold replica repeats the vectors.'],
 ['Note S7','H-21k and H-171k order-seven readbacks','R2 is the denominator for the C5 tests. Pair X to Y uses X as denominator'],
 ['S2f','Deletion ranges reselect the minimum on each side','One measurement per setting removed. These ranges are sensitivity analyses'],
 ['5','A-21k follow-up search. Step times in ms, throughputs in ns/day','5 Timings, 5 Finalists, 5 Omit block. Three randomized blocks. Pilots excluded from formal means'],
 ['5','Eligibility uses both references and all 15 configurations','5 Eligibility and 5 Screen. The 5 Frames tab identifies the reference. Frame numbers 15–19 identify initial snapshots. Trajectories give time in ps'],
 ['Note S5','S5 Split and window crosses four splits and two assignment rules at both common grids','For each grid, split and rule divide the larger peak force or dipole error over 15 frames by 1e-4. Values at or below 1 pass. Gauss1 and gauss2 use the two reported beta values. Blank GPU entries denote CPU-only combinations. All CPU errors use a fixed 0.9 nm reference.'],
 ['Note S7','5 Molecular net forces takes whole-system norms after summing total atomic forces per water','Raw vector norms in kJ/mol/nm. The ratios relate molecular to atomic norms. No molecule was selected or excluded'],
 ['Note S7','5 Momentum removal checks the initial centre-of-mass kinetic energy and the energy slope','Slopes in J/mol/ns/atom. The second slope omits the time-zero sample. Energy per atom uses J/mol/atom'],
 ['5e,f and Note S5','S5 Output vectors uses all 20 new frames. S5 Omitted term compares two force implementations at common dipoles.','Difference_over_gpu uses the GPU vector norm. CPU and GPU errors use independent reference calculations. Projection is scaled by the squared CPU force norm.'],
 ['5d','All spreading combines permanent deposition, induced spreading outside the iterations and iterative spreading.','The iterative component is a subset of the total. See joint_tuning.components and Supplementary Note S7.'],
 ['6f','6f Schedules compares ESP paths C, D and F within the same five timing blocks.','XY denotes mean time X divided by mean time Y. CD is a retrospective comparison. CF changes only the initial convolution. FD also changes width, thread layout and field recovery.'],
 ['Fig. 3a and Note S9','S9 Long preparation identifies the common PME NPT endpoint before separate 100 ps equilibrations.','See a21_nve_preparation.json and endpoint_energy.py. The 2 ns ESP comparison from its own NPT endpoint in Table S8 is separate.'],
 ['5d and Note S7','5d Convolution timing sums the five intervals outside the iterations, in ms per evaluation.','The initial_induced fields retained their original names when moved to the end for four points. Before and after refer to the iterative solve.'],
 ['Note S5','Switching from five points to the native four-point stencil at 0.6 nm on 90³','5 Change in width uses CPU vector differences against one 0.9 nm reference. The gpu columns use the common 1.2 nm reference. The 5 Width screen sheet compares all 16 pairs on the GPU'],
 ['Fig S5a,b','Fig S5 Widths gives 100 times the ratio of maximum errors minus 100','Each change pairs five and four points at fixed grid, cutoff and fit. Crosses marks a new dipole error above 1e-4'],
 ['Fig S5c,d','Fig S5 Targets uses the same 12 measured settings and 15 screening frames','Ratios are retrospective. Counts on the 20 new frames use only the two original selections. A setting exactly at the target passes'],
 ['5a,b','5b Shared assignment tests six profiles, two widths and two meshes on 15 frames','One Gaussian reference at 0.9 nm. gauss0, gauss1 and gauss2 use the beta column. single denotes the original prolate'],
 ['5a,b','5b Origin pairs uses identical CPU configurations for five points and both four-point origins. Errors are unscaled fractions.','5b Origin maxima takes the larger of the two peaks on 15 frames. A pass requires at most 1e-4. The recovered percentage is 100 times (aligned − staggered)/(aligned − five) for these maxima. Radial ratios below 2e-9 are numerical residuals.'],
 ['Note S8','S8 Block dispersion gives means and sample SDs of 25 signed 2 ns slopes in units of 10⁻⁵ kJ/mol/ns/atom.','Use water_statistics.py. Pearson correlation uses the first 24 slopes and the last 24. These intervals share endpoints and are not independent repeats.'],
 ['Table S8','S8 NPT endpoints gives 2 ns fits in J/mol/ns/atom from each NPT endpoint. S8 Restarts gives whole-box energy readings in kJ/mol at the seven joins in each ESP record.','Use endpoint_energy.py on npt_endpoint_nve.zip. Alternate slopes retain the first reading after each restart instead of the last reading before it. Only A_PME reuses a prefix of Fig. 3 in these four runs.'],
 ['Fig. 3 and Table S8','S8 Two ns windows gives signed fits and absolute slope differences in J/mol/ns/atom.','Compare 25 consecutive intervals of the long PME and ESP runs at equal elapsed time. Adjacent intervals share an endpoint. Each model has one 50 ns pair.'],
 ['Note S8','S8 Energy reuse compares the 2 ns entries with the prefixes of the 50 ns records.','Signed drift in J/mol/ns/atom. Only the AMOEBA ESP short record differs. HIPPO common-volume segments are separate from these rows.'],
 ['5','P is assignment width on the induced pair block only','5 Width pairs gives ratios of five-point to four-point mean times on paired grids at fixed fit and cutoff. A ratio above one favours four points'],
 ['5c and Note S7','5 Time ratios compares two PME and three ESP settings within the second search','Ratio of mean times and individual ratios by timing block. Time reduction is relative to the PME time. For each cutoff 5 Pilot groups sorts the short measurements'],
 ['5d','Synchronized operation times, ms per evaluation','5 Components and 5 Profile samples. Evaluations 101–132. The calls column counts mutual field applications. Geometry includes a synchronization even without cache updates'],
 ['5','Cross-validation uses both references on every new frame','5 Holdout gives all errors. 5 Paired checks gives maxima and numbers of frames over the target, split by generator and velocity seed'],
 ['Note S5','Independent static comparison, reciprocity and finite differences','5 CPU GPU compares differences of relative errors. GPU checks uses steps in nm and energies in kJ/mol. Directional derivatives in kJ/mol/nm'],
 ['Note S7','Four 100 ps constant-energy runs. Two shared starts','5 NVE energy is in kJ/mol per cell. The drift column in 5 NVE fits uses J/mol/atom/ps, the spread statistics use J/mol/atom'],
 ['6e and Note S7','6e Water outputs and 6e Water summary compare all seven paths to the common 1.20 nm reference. ESP also has the 0.60 nm reference. All 7,160 waters contribute.','Site is the relative RMS error in total atomic force. Net and torque sum per molecule before forming the box norm. Percent changes use C on the same frame, ms uses five timing blocks.'],
 ['2','Ratio of means over the reported timing records','Strict common job attempt, block and GPU subset shown separately'],
 ['Note S5','S5 P4 joins compares the stored four-point polynomials and their first two derivatives in grid units.','Left minus right limits, evaluated in double precision from float coefficients. Join 64 shifts support by one site. Lane maxima are absolute.'],
 ['Note S7','S7 Common outputs uses a shared 1.20 nm reference for all seven paths.','Relative RMS errors on the same 35 frames. Joint takes the larger of multipole force and induced dipole errors. Columns ending in over_A or over_D use the indicated path on the same frame as denominator. Use joint_over_D for path F to compare the five-point implementation without the unused convolution against four points.'],
 ['Note S7','S7 Replay positions partitions the squared difference between two evaluations of C.','Counts refer to stored coordinates before periodic wrapping. Each outside fraction is a fraction of the squared difference for a whole-system vector, independent of any reference.'],
 ['6f and Note S7','S7 Four devices lists static errors for the original search and three checks in the same frame order. The four jobs used different H100 PCIe devices.','The search and the two split runs start a new context for the 20 later frames. The single run reuses the context from the 15 screening frames. All use the same two references per method. S7 Device maxima takes maxima over 20 frames per job and method. For the paired results take the maximum of joint per method and frame over both references, then subtract PME from ESP within each job.'],
 ['5e,f','Twenty saved configurations grouped by generator and seed. Each group runs from 20 to 100 ps.','For each path and output take the larger of the two errors against the finite references on each frame. Divide by 1e-4. The static jobs in Note S7 are separate evaluations.'],
 ['Note S7','S7 Context bounds compares the one- and two-context evaluations of the selected PME A and ESP D using their distances to the same archived search output.','One_vs_prior and two_vs_prior are normalized by prior_norm. The bounds use either ref_norm or two_error_norm. Error_upper adds the upper change relative to the reference to two_error. Each frame appears twice, once per reference.'],
 ['Note S7','S7 Context ratios gives the vector difference between two ways of reading stored positions for C.','Sequence is one-based. Method, seed and time identify the saved configuration. The denominators are the reference norm and the error norm for the two-context calculation.'],
 ['Note S7','Static queries for ESP path C, one context versus two. Rows 16 to 35 in input sequence order.','S7 Context outputs lists relative RMS errors against each stored reference. Net sums the force on each water before taking the norm over 7,160 molecules. Net_difference normalizes the norm of the vector difference by the same reference.'],
 ['Note S5','Each of four grids has 7 windows and 5 frames. Values are in units of 1e-5.','S5 Window maxima uses the larger of the maximum force and dipole errors. The last column of the paper table selects the best of three all-four-point settings.'],
 ['6a','Relative position of the 4-point grid on 35 A-21k configurations. CPU double precision.','6a Offsets. Align each axis by shifting the corresponding mesh coordinate by 0.5. Pool by number of aligned axes. Errors are relative RMS before normalization.'],
 ['Note S5, Fig. 6a,b','Retrospective estimates of whole-system errors. Units of the target for errors and its square for coefficients.','6 Axis terms uses only 15 screen frames. 6 Axis test and 6 Axis summary use 20 later frames. Translated excludes duplicate origins. A false pass underestimates the error enough to change the decision.'],
 ['Note S5','Four common translations with staggered or aligned grids. All shifts in cells.','S5 Dipole errors. Permanent and coupling are separate normalized norms. Cosine is their signed inner product divided by the product of their norms.'],
 ['Note S5','Two grids and six scalar splits. Four points with both relative origins.','S5 Origins by split. Uses the same permanent and induced assignment rules in every row. Stage later reuses the 20 archive configurations.'],
 ['Note S7','Double-precision checks of all 12 settings timed in Fig. 5 and two controls.','S7 All settings. CPU and common are the 0.90 and 1.20 nm references. Threshold counts use 0.0001 and 0.000095.'],
 ['Note S7','Whole-system relative torque from total site forces about each water centre of mass.','5 Molecular torque. Torque norms in kJ/mol. The denominator uses all 7,160 waters.'],
 ['6a and Note S5','Fixed five-point origin, 20 later configurations, all eight offsets. Whole-system force and dipole errors.','6a Additional refs uses 0.60 and 1.20 nm reference vectors. 6a Failure counts includes the 0.90 nm reference from 6a Offsets on the same 20 frames.'],
 ['6b','Charge and rank fits with the five-point grid fixed. Each geometry uses the 35 configurations of Fig. 6a.','6b Fits lists both contributions and their inner product. A cosine below the limit meets the target. S5 Angle criterion covers the separate common translations.'],
 ['6c,d','Six scalar splits and two relative origins at each grid size','6cd Joint thresholds contains unscaled relative RMS errors. Numbers in the Aligned and Staggered columns are joint_upper_exclusive and joint_lower_inclusive divided by 1e-4, respectively. Plot relative_decrease_percent, the percentage reduction from the aligned peak. Blue shading marks the one row with changes_at_target true. Lower_dipole_frames counts frames with a smaller dipole error after staggering. All twelve settings share the same 35 frames.'],
 ['6c,d and Note S5','6cd Passing counts enumerates every threshold interval for the two grid positions. Absolute relative errors, no rescaling.','Lower endpoint included, upper excluded. An empty upper endpoint means no upper limit. Gain counts additional settings meeting both thresholds after the shift. The target 1e-4 belongs to one interval. All 35 frames per setting contribute.'],
 ['6e,f','Original PME A, modified PME B, ESP five points C, mixed D, mixed with 32 spread threads E. F and G omit the initial convolution in C and B, respectively. In 6e each abscissa is the mean step time in five blocks.','6ef Paths and 6ef Timings. Five blocks, sample SD, 1 fs steps. Times in ms include the final energy read. In Archive timings, B immediately precedes A within each block. Their relative order did not reverse.'],
 ['6f','6f Plotted ratios contains all six rows in plotting order. Each marker is a single block. The short line is a ratio of mean step times.','All ratios show D throughput divided by that of the labelled path. ED changes only the spreading thread count. CD is retrospective.'],
 ['6f','Use 6f Direct ratios. Divide mean step time of each PME implementation (A, B or G) by mean time of ESP D. All three contrasts were planned.','Five blocks with varied run positions. In all five, B ran immediately before A, so their difference can include order effects. Original PME A is the benchmark. B and G are diagnostics at the same inputs. The Archive tables also provide the five-point comparisons BC and GF.'],
 ['Note S7','6f Ratios records all six paths relative to the original A for reference. 6f Direct ratios gives the three PME rows. See 6f Schedules for rows C and F.','XY gives time X divided by time Y, hence throughput Y divided by throughput X. Paired limits use one block at a time. Omit limits drop one block.'],
 ['Archive','All seven paths in acquisition order, including two experimental PME variants outside the benchmark.','Archive implementations, Archive timings and Archive comparisons. B reuses weights, changes spreading and fuses recovery. G also omits the initial convolution.'],
 ['Note S7','Reproduction across contexts, both original references and net force on the entire box','S7 Net box force gives kJ/mol/nm. S7 Replay check compares A and D to the earlier search. S7 Continuous compares the two runs with path C.'],
 ['2a,c','AMOEBA Coulomb and both HIPPO grids at 21,480 atoms','2a Grids gives widths, node counts and percentages retained and removed for 60³ and 80³ ESP against 147³ PME, then the two HIPPO interactions. For the 80³ times and sample standard deviations use the three pairs in 2f Paired steps. Only 60³ has an A-21k FFT profile and a 50 ns trajectory.'],
 ['3c,d','Sensitivity to energy fit duration and starting time','The plot shows 5–50 ns. Divide absolute ESP by absolute PME slope for the full 50 ns row of each model in 3cd Energy slopes. 3cd All intervals gives the median and full range of the absolute slope. 3cd Ranges compares those ranges over all starting times at 1 ps spacing. All slopes in J/mol/ns/atom.'],
 ['Note S7','Fits to the 50 ns traces in 3ab Energy and 1 ps records in nve_1ps.csv.gz','3cd Energy slopes uses every 1 ps sample. Each adjacent pair of 10 ns blocks shares one endpoint.'],
 ['Note S7','Reuse the two batches of 15 and 20 configurations. No new trajectories.','S7 Controls errors, S7 Controls paired, S7 Controls derivatives and S7 Controls profiles. Full derivative step in nm, energy in kJ/mol, slope in kJ/mol/nm. Profiles in ms apart from calls.'],
 ['2g,h','2gh Joint ratios takes the larger error within each method and then divides the two maxima on that frame. Each output ratio has its own denominator.','For each of the 75 paired comparisons the dipole error exceeds the force error for both operators. Hence the dipole and joint ratios coincide. The larger output ratio need not equal the joint ratio.'],
 ['Discussion and Note S5','S5 Powers uses ordered source and target ranks. Read ranks 0, 1 and 2 as charge, dipole and quadrupole.','For the selected window add the two unrounded share_of_numerator entries for (0, 2) and (2, 0) to obtain the combined fraction. The extra force derivative acts at the target.'],
 ['3e','Oxygen pair distributions from one 2 ns NPT pair per model. The curve is the ESP value minus the PME value, scaled by 1,000 for plotting.','3e Structure contains the difference before scaling. The five paired NVE measurements in panel f are separate.'],
 ['2g,h','2gh Output ratios contains one row per frame, output and operator. CPU calculations on the 80-cubed grid use the same input and reference as S2g,h.','Divide the relative RMS error in each output by the corresponding error on 147-cubed PME from S9d Screening CPU and S9d Later CPU. Use each operator on the same 25 frames. Plot median and range within each output and operator. In g hold the spline fixed. In h hold the prolate split fixed and expand the scale near 1.'],
 ['S2g and Note S7','S2g Fixed spline compares two splits on identical five-point splines using 25 saved frames at two grid sizes. All calculations use double precision and the 0.90 nm cutoff.','S2g Split pairs divides each joint error by that of the automatic 147-cubed PME grid on that frame. Plot gaussian_over_original and prolate_over_original as medians and full ranges. split_ratio divides Gaussian by prolate at fixed grid and spline.'],
 ['S2h and Note S7','A-21k in double precision at 0.90 nm. ESP split, Fourier modes and near field held fixed.','S2 Band raw contains both five-point windows and the wide diagnostics. In S2 Band pairs, ratios divide by the original 147-cubed PME error on that frame. Reductions compare the fitted window with the five-point spline on ESP.'],
 ['Note S5, unequal sources','Add and subtract the fixed field from the opposite-channel derivative check to each archived permanent field. Algebraic test on A-21k, independent of the physical acceptance test.','S5 Unequal sources uses a 90-cubed grid, mixed windows and the charge fit. Force is the relative error in the two-channel force. Direct and polar use their respective reference norms. Scale is the norm ratio to the unperturbed reference dipoles. Extra uses that unperturbed norm.'],
 ['Note S5, unequal sources','S5 Unequal ranges contrasts 35 pairs across the two relative positions of the grids.','A positive count in lower denotes cases with a smaller value for staggered grids. Cross is twice the inner product divided by the squared reference norm of that channel.'],
 ['Note S5','S5 Nyquist lists the 35 archived A-21k cells in three batches. The columns use 60³ and 80³ at 0.90 nm and 90³ at 0.60 nm.','In a cubic cell of side L, the smallest possible q on an even-grid Nyquist face is pi times the cutoff times the grid width divided by L. Compare with 18, the retained AMOEBA radial cutoff. This geometry check uses no new force data.'],
 ['Note S5','S5 Offset pairs and S5 Offset counts split the same 420 differences by the sign of the cross term after shifting, using the common 0.90 nm CPU reference.','Errors are divided by 1e-4. Cross terms use its square. Quadrature omits the cross term algebraically. Within lower_positive, compare cross_staggered with cross_aligned. For a larger cross term, compare its increase with the drop in squared quadrature. Needs_negative identifies frames passing for dipoles only with that negative term. The 12 groups reuse the same 35 frames.'],
 ['Note S5, Fig. 6b','420 pairs of aligned and staggered grids. Subtract staggered from aligned within each frame.','S5 Squared terms uses units of (1e-4) squared. The cross fraction divides the change in twice the inner product by the change in the squared dipole error.'],
 ['Note S7','S7 Search coverage lists the original 112 and 64 settings, with the numerical benchmark from Fig. 2 and the maximum joint error for each.','Compare the largest grid and lowest joint error within each search, method and cutoff. PME_beta is the Ewald splitting parameter times the cutoff. automatic_PME_beta is the fixed benchmark value. At 1.20 nm the two reference columns in the first search coincide. The criterion for formal timing stayed at 1e-4. Pilot measurements were used only for selection. An empty later field indicates that the setting was not rechecked in that search.'],
 ['6e,f','6ef Joint frames takes the largest GPU error over both references and both outputs on each of the 35 frames.','The largest entry in each column, divided by 1e-4, is the ordinate in Fig. 6e. Use all digits when comparing to a target. See 6ef Paths for the mean step times and the path names. The common-reference comparisons in S7 Common outputs use only the 1.20 nm reference.'],
 ['Table 1 and Note S7','Best measured PME errors in the two parameter screens at a target of 1e-4.','S7 Search errors uses the largest error over force, dipoles, frames and two references for each input. The separate five-frame 147-cubed benchmark uses the original reference.'],
 ['S9a,b','The two A-21k rows are listed in S9ab A21 comparison. The PME grid is 147 cubed in both rows.','The 60-cubed benchmark uses S9ab Accuracy. The 80-cubed comparison uses both methods from 2ef Grid comparison. The PME parameter values agree, but the GPU outputs were recorded separately. In panels a and b, divide the maximum joint and total-force errors by 1e-4, respectively.'],
 ['Note S7','S7 PME repeats takes 147-cubed PME scalar errors from seven static cases, each with the same five frames. The label N identifies the accompanying ESP mesh.','For each PME value subtract the one 80-cubed ESP record for that frame. The scan_PME_dipole series supplies Figs. 2e and S9c. Repeated scalar errors do not bound changes of the error vector.'],
 ['S9c','At 0.9 nm in A-21k take the larger of the whole-box errors in multipole force and dipoles on each frame.','S9c Paired errors gives ESP divided by PME. The bounds use one finite reference refinement in both numerator and denominator. Same five frames for each grid. For the smallest absolute margin on the 80³ grid take the minimum of PME_joint_lo minus ESP_joint_hi within each matched frame.'],
 ['S9c,d','Frame-matched error ratios for 72³ and 80³ ESP against original 147³ PME at 0.90 nm.','S9cd Ratios lists joint_ratio for both grids and force_ratio for the force comparison on 80³. Panel c uses the original GPU data and the three bounds in S9c Paired errors. All five force_ratio intervals span one. Panel d uses the 0.90 nm reference on the same five frames and the 1.20 nm reference on 20 later frames.'],
 ['S9d','S9d Later CPU checks four operators on 20 archived frames. The panel uses force_common and dipole_common (1.2 nm).','S9d Replay summary separates the independent 0.9 nm CPU reference and the archived 1.2 nm reference. S9d Screening CPU checks the same four operators on frames 15–19. All CPU tests are retrospective.'],
 ['Note S7','Stored frame 26 only. In S7 Context bounds select reference_nm 1.20 and arms A and D.','Divide one_error, two_error and error_upper by 1e-4. Round the cap up to 0.001. Use 100 times lower_vs_error and upper_vs_error for the last column. Round endpoints outwards to 0.01 percentage point. Each row uses the norm of that output’s error in the final two-context job.'],
 ['Note S7','Net force and torque use total atomic forces and the common 1.2 nm reference. See 5 Molecular net forces and 5 Molecular torque.','S7 Projection splits the net force difference into the multipole contribution and the vector remainder. Both norms use the net reference. Remainder_fraction divides by the total error norm.'],
 ['6f and Note S7','S7 Fixed paths gives the smallest common error target admitting each path on 35 saved frames against both references.','Raw relative errors. Eligibility uses unrounded maxima of atomic multipole force and induced dipole errors. These are fixed-input checks.'],
 ['2e','Peak joint errors for seven grid widths. Larger of the two whole-box relative RMS errors over five common frames.','Multiply ESP_max_joint and PME_max_joint in 2ef Grid comparison by 1e5. Threshold at 10. The filled square also has frame_upper below one, accounting for finite reference refinement on both sides.'],
 ['S9','Run order and paired ratios.','S9 Run order groups each width by the method run first. Divide the mean PME step time by mean ESP time in that subset. shared_gpus counts devices contributing to both orders at that width. The three pairs for 80 cubed use two devices with no overlap between orders. No pooling across widths.'],
 ['2f','Original 147³ PME path at tolerance 1e-5, measured alongside each ESP grid.','2f Paired steps gives 23 block pairs, step times in ms. 2ef Grid comparison reports ratios of mean times and extrema of individual pairs. No timings pooled across grid sizes. Horizontal positions in Fig. 2e,f are proportional to grid width.'],
 ['Table S3','A-21k. Each execution used one H100 PCIe. The 41 runs span five device identifiers.','In c5/timing_runs.csv select cases beginning with A-21k. Use the six PME@ input levels and ESP. For the paired 147³ comparisons use 2f Paired steps.'],
 ['2d','The CUDA labels identify module selections for HIPPO.','The labels alone do not identify the exact runtime libraries. The near-field shares in the ESP profile use summed ESP kernel time.'],
 ['2b','Kernel durations per atom per evaluation, ns','The labels give PME_fft_ns_atom and ESP_fft_ns_atom to three significant figures. Divide fft_gap_ns_atom by kernel_gap_ns_atom for the fraction of the kernel time difference explained by transforms.'],
 ['3a,b','t in ns. Energies in J/mol/atom relative to t = 0','50 ps display. Fit uses full nve_1ps.csv.gz'],
 ['3f','3f Diffusion and 3f Differences use 10⁻⁹ m²/s. The graph and 3f Paired intervals use 10⁻¹² m²/s.','ESP minus PME within each of five pairs. Filled symbols show means and bars show two-sided 95% paired t intervals (four degrees of freedom) for each model separately. Columns mean_omit_i give the four-pair mean after omitting pair i.'],
 ['Fig. S12','S12 Energies gives total potential energy and the AMOEBA multipole contribution in kJ/mol for a whole box. Frames 15 to 19 span 36–40 ps.','The ten original records are identified by source and SHA-256. The second 147³ PME series from the grid survey has no matching ESP in these rows.'],
 ['Fig. S12','S12 Differences gives absolute errors of potential energy differences in kJ/mol. Each set of ten pairs shares five frames.','Use the tighter same-job reference for water and the tighter 0.90 nm reference for both 1EZG jobs. Figure panels a to d use A-21k, A-21k-N80, L1 and L1-c0.9.'],
 ['Fig. S12','S12 Maxima gives signed mean residuals and maximum errors of differences in kJ/mol. Omit columns repeat the maximum without one frame.','Alternative references are the same-job baseline for water and the tighter 0.70 nm solution reference. The comparison of total potentials is separate from the multipole component. See static_gaps.py.'],
 ['Fig. S11','S11 First part compares the first 250 ps of each short run with 49,751 overlapping windows of the long trace, including both endpoints.','Fit signed slopes in J/mol/ns/atom. Each first segment precedes the first production restart. The full windows advance by 1 ps. No inference of independent replication.'],
 ['7g–i and Table S10','7ghi Omit pair gives full ESP minus PME changes and the three changes on omitting matching replica numbers.','Use each of the 1,501 observations from 5 through 20 ns per replica. A blank omission means all three pairs. Units are nm for backbone RMSD and heavy-atom radius of gyration and fractions for Q.'],
 ['Fig. S11','S11 Signed drift gives signed slopes in J/mol/ns/atom. The first and last starting indices are 0 and 48,000 ps.','Compare 48,001 overlapping 2 ns windows of the 50 ns trajectory with the five independent 2 ns runs for each model and method. Pair numbers match Table S11.'],
 ['Note S7 and Fig. 2e,f','S7 Run linkage gives the grids, profile and plugin evidence for 80³ ESP and 147³ PME. Job is the recorded execution ID. Block numbers begin at zero.','S7 Same job compares the same five frames on one H200. The primary scan uses the H100 PCIe record for PME. Both PME peaks round to 1.298 in Fig. 2e. The same H200 ESP measurements enter both comparisons. Timings were paired on H100 PCIe only. See run_linkage.py.'],
 ['6f','6f Window control divides mean time for F by mean time for D. F omits the unused convolution in C. D performs the five-point convolution after the solve. D uses four points and four spread threads for induced pairs, F uses five points and 32 threads.','The means use the same five timing blocks as 6f Direct ratios. Ratio above one favours D.'],
 ['Fig. S11','S11 Quarter ns gives signed slopes in J/mol/ns/atom with 251 samples per interval. S11 Signs summarizes the signs.','Long runs use consecutive windows sharing one endpoint. Short runs use the two recorded endpoint values of each separate part. Counts describe dependent segments.'],
 ['Fig. S11','S11 HIPPO protocol gives volumes, mean temperatures, grids and input states.','For the long runs, compute temperature from kinetic energy with 42,960 degrees of freedom. The independent runs use the temperatures in the sampled records. See signed_drift.py.'],
 ['3 and Fig. S10','S10 Omit pair gives the mean of the paired absolute drift differences in J/mol/ns/atom. Each observation is |ESP| minus |PME|.','The first row per model and fit uses all five pairs. Each remaining row drops the indicated seed for both methods. The minimum and maximum across these five omissions describe sensitivity to the choice of pairs.'],
 ['Fig. S10','S10 Pairs and S10 Fits give signed slopes and differences in magnitudes in J/mol/ns/atom. S10 Segments gives energies in kJ/mol for a box of 21,480 atoms.','Use paired_energy.py. Whole uses 2,001 times. Separate intercepts use 8 × 251 readings including both versions of each junction. Differences are |ESP| minus |PME|. These are the diffusion runs in Table S11.'],
 ['3f and Table S11','3f Pair temperatures gives preparation seed, recorded job identifiers and 2,001-point mean temperatures (K).','Use water_statistics.py with diffusion_temperature.zip. The NVE identifiers come from each merged record. The two methods in one pair use the same NVT final state.'],
 ['Table S11','S11 D dispersion gives D in 10⁻⁹ m²/s.','Across the five runs of each model and method, divide the range or the sample standard deviation by the corresponding mean and multiply by 100.'],
 ['3f and Table S11','3f Oxygen MSD gives drift-corrected mean-square displacements in nm². Each column names the water model, pair number and method.','Fit rows with lag indices 100–499 and an intercept, giving each lag equal weight. Multiply slope by 1000/6 for D in 10⁻⁹ m²/s. See 3f MSD fits and diffusion_replay.py for exact source values and checksums.'],
 ['Table S9','S9 100 ps fits includes energy slopes in kJ/mol/ns/atom and J/mol/ns/atom. Differences use ESP minus PME in kJ/mol/ns/atom.','Run short_nve.py on short_nve.zip. Each pair has the same state and baseline System hashes. HIPPO PME reuses the PME_0p7 trace from Fig. S8.'],
 ['Fig. 7 and Table S12','S7 L1 runs checks six retained temperature records and one discarded segment. Structure averages use 5–20 ns, inclusive.','Run trajectory_audit.py on trajectory_energy.zip and trajectory_records.json. The two 200 ps temperature summaries bracket the inferred ESP 1 checkpoint.'],
 ['Note S9','S9 Paired energy gives signed slopes for 40 seed pairs in kJ/mol/ns/atom. The full fit has 2,001 samples and skip20 has 1,981. Scale is the multiplier for the initial velocity draw.','Compare the two complete settings. ESP has a periodic 14–7 grid and PME has a switched cutoff with a dispersion correction. Raw records are in trajectory_energy.zip.'],
 ['Note S5','S5 HIPPO Coulomb evaluates two fixed windows with their respective scalar fits.','Three spectral proxies are dimensionless. Force and field use independent normalizations. Rebuild the two rows with hippo_coulomb_score.py and hippo_coulomb_inputs.json. No window search is needed.'],
 ['7a,b','Cutoffs in PME / ESP order, nm','Use rows with in_7a set for panel a. All three five-block series appear in b'],
 ['7a','Same state, 2 fs outer steps. Whiskers span throughput of five runs','Throughput in ns/day = 172.8 divided by mean step time in ms'],
 ['7c and Note S7','7c Peak bounds gives extrema over five frames and each set of outputs for the whole solution. The joint test uses multipole force and direct dipoles. The second test adds total force.','Each cutoff has its own reference. The final two columns give the interval of targets excluding only ESP at 0.7 nm even after the recorded refinement. This retrospective check does not add timing pairs.'],
 ['7b','Whiskers span ratios of paired block times','Read ratio of the two mean times within each comparison. No 0.9 vs 0.9 pairs'],
 ['S7','Cutoff response in the faster direction per method','Normalize the shift by the unchanged method. The two series are separate'],
 ['S2f','Curves span 1.30e-5 to 1.45e-4','Shading ends at the maximum across methods of the minimum all_three in S2f Ranks'],
 ['S8','Work and slopes in kJ/mol/nm. Energies in kJ/mol','Displacements at multiples of step_nm. The second stencil uses twice that spacing'],
 ['S8','D6 shift in each axis is half a grid cell','Remaining relative molecular force error after subtraction is a static diagnostic'],
 ['7c','7c Force weights gives the percentage contribution of the protein to the squared reference multipole force norm at 0.70 nm, initial reference.','Count times the squared RMS for the protein divided by the same quantity for the solution. Panel c gives the mean over 5 frames.'],
 ['7c','Entire 1EZG solution at 0.7 and 0.9 nm','Range and maximum of five frames. Other cutoffs and group data in S7'],
 ['7','Trajectory means use 5 through 20 ns inclusive','0.5 ns display bins include last point in last bin'],
 ['Fig S1','Scalar fit, window control and polynomial joins','See Fig S1 Fits, S5 Window test, S5 Static particles, Fig S1 Windows and Fig S1 Tables'],
 ['S1c,d and 2d','Reanalysis on saved coordinates, double precision','Fixed_mu_force and response_force are norms divided by the reference multipole-force norm'],
 ['S1c,d','Cosine of force changes. Relative_reduction is a fraction','observed_gain uses symmetric scaling. Reference means force (kJ/mol/nm), dipole (e nm)'],
 ['S5e and 4d','4d Response provides the first five frames of the cutoff study and three controls from Fig. S3b','Negative relative_change means that recomputing the dipoles reduced the whole-system force error'],
 ['S1c,d','Work checks on frame 15 only. Unreported rows left blank','rank4 and rank5 use rank weights, charge5 weights only the charge term. All use full multipoles'],
 ['Fig S2','A-21k errors, solver change and timing sensitivity','See S2e Scan, 4a Bounds, S2f Normalized and S2f Deletions'],
 ['S6–S8','Historical controls only, see Note S10','Original CSVs listed in File index'],
 ['S7','Archived phase "heldout" is an index label','AMOEBA mesh and cutoff scans use those frames too'],
 ['S9','Periodic 14-7 experiment. Slopes in kJ/mol/ns/atom','Reported slopes omit first 20 ps. Match by seed']])
x,v,t,(w,dw)=geometry()
tab('1ab Coulomb',['r_rc','near','far','m1_near','m3_near','m5_near'],zip(x,v[0],1-v[0],*v[1:]))
from audit_c5 import cutoff_control
tab('S1 Stored endpoint',['r_rc','C3_m4','C3_m5','C5_m4','C5_m5'],zip(*cutoff_control()))
tab('1c Window',['offset_cells','W','dW_du'],zip(t,w,dw))
tab('1c Four points',['offset_cells','W','dW_du'],zip(*window_four()))
tab('1c Sites',['points','lane','offset_cells','weight_phase_0.31','cube_size'],
    ([p,j,z[k],v[k],p**3] for p,z,v in tap_sets() for j,k in enumerate(range(p))))
from make_figures_c5 import site_origins
tab('1c Origins',['points','delta_cells','lane','offset_cells','cube_size'],
    ([p,delta,j,v,p**3] for p,delta,z in site_origins() for j,v in enumerate(z)))
from endpoint_test import bands,curves,summary
r,curved=curves()
q,banded=bands()
tab('1d Cutoff',['r_rc','C3_m5','C4_m5','C5_m5'],zip(r,*curved))
tab('1e Bands',['Q','C3_J','C4_J','C5_J'],zip(q,*banded))
fromcsv('1de Endpoint fits',list(summary()))
from rank_powers import rebuild
tab('S5 Powers',['window','source','target','alias','omitted','denominator','share_of_numerator'],
    [(window,i,j,a[i,j],o[i,j],d[i,j],(a[i,j]+o[i,j])/(a+o).sum()) for window,a,o,d in rebuild() for i,j in np.ndindex((3,3))])
from audit_c5 import control_data
fromcsv('S5 Window test',list(control_data()))
fromcsv('S5 Static particles',read('static_particles'))
from endpoint_test import experiment
from join_checks import check_windows,check_tables
fromcsv('1f Finite spectrum',experiment('orders'))
fromcsv('Fig S1 Fits',experiment(True))
from audit_c5 import leave_frames,force_remainder
fromcsv('S2e Leave frames',list(leave_frames()))
fromcsv('S7 Force remainder',list(force_remainder()))
fromcsv('Fig S1 Windows',list(check_windows()))
fromcsv('Fig S1 Tables',list(check_tables()))
from cutoff_jump import pool
fromcsv('1d Cutoff jump',read('cutoff_jump'))
fromcsv('1d Pooled',list(pool(read('cutoff_jump'))))
fromcsv('4a Response',read('response_c5'))
from output_checks import thresholds,inversion,check
check()
fromcsv('4a Counterexamples',list(inversion()))
fromcsv('S2f Requirements',list(thresholds()))
grids={(q['method'],q['ewald_input'] if q['method']=='PME' else q['grid']):q['grid'] for q in read('scan_frames') if q['study']=='mesh'}
tab('S2e Scan',['method','input_tol_or_N','mesh_N','n','ms_mean','ms_sd','ns_day','RRMS_force','RRMS_dipole','max_over_1e-4','pass_both_1e-4','RRMS_total','n_pass_1e-4','n_pass_1.33e-5'],
    [(m,k,grids[(m,k)],a['n'],a['mean'],a['sd'],86.4/a['mean'],v[MET[0]],v[MET[1]],max(v[k] for k in MET)*1e4,max(v[q] for q in MET)<=1e-4,max(r['total_force'] for r in screen_data() if r['study']=='mesh' and r['grid']==grids[m,k] and r['method']==m),*[sum(v[q]<=tau for q in MET) for tau in [1e-4,1.33e-5]]) for m,k,a,v in sweep()])
import seven_cutoffs as seven
seven.validate()
fromcsv('4d Response',list(seven.independent_force_check()))
fromcsv('4bc Screen',list(seven.maxima()))
fromcsv('S3 Repeated settings',list(seven.repeat_screen()))
fromcsv('S3 Counts',list(seven.rates()))
fromcsv('S3 Targets',list(seven.sensitivity()))
fromcsv('S3 Omit frame',list(seven.omissions_of_frames()))
fromcsv('S3 Pilot margins',list(seven.selection_margins()))
fromcsv('S4 All timings',list(seven.timings()))
fromcsv('S4a Finalists',list(seven.finalists()))
fromcsv('S4b Ratios',list(seven.comparisons()))
fromcsv('S4a Throughput',list(seven.rate_response()))
fromcsv('S4a Boundaries',list(seven.boundaries()))
fromcsv('S3 Pilot sensitivity',list(seven.pilot_sensitivity()))
from selection_checks import readback
fromcsv('S4ef Static checks',list(readback()))
from origin_checks import archived
fromcsv('S5ef Origins',archived())
from paired_checks import force_difference
fromcsv('4d Paired differences',list(force_difference()))
import box_work as bw
work=bw.check(bw.archived())
fromcsv('S1 Work',work)
fromcsv('S1 Work RMS',list(bw.aggregate(work)))
import grid_tradeoff as gt
fromcsv('4ef Grids and steps',list(gt.same_cutoff()))
fromcsv('4ef Equal fractions',list(gt.equal_fraction()))
fromcsv('5 Matched profiles',list(gt.by_operation()))
fromcsv('S3f Stencils',read('assignment_checks'))
def window_maxima():
    data=read('assignment_checks')
    for rc,n in [(.6,90),(.6,96),(.6,108),(.9,60)]:
        subset=[v for v in data if float(v['rc_nm'])==rc and int(v['N'])==n]
        assert len(subset)==35
        items=[]
        for method,width in [('P5','0')]+[(m,z) for m in ('P4_mutual','P4_all') for z in ('2','16','weighted')]:
            a=[v for v in subset if v['assignment']==method and v['m']==width]
            assert sorted(int(v['frame']) for v in a)==list(range(15,20))
            f,d=[max(float(v[k]) for v in a)*1.e5 for k in ('multipole_force','dipole')]
            items.append(dict(rc_nm=rc,N=n,assignment=method,density=width,force=f,dipole=d,joint=max(f,d)))
        best=min(r['joint'] for r in items if r['assignment']=='P4_all')
        for r in items:
            include=r['assignment']!='P4_all' or r['joint']==best
            yield dict(**r,in_table=include,rounded=f"{r['joint']:.3f}")
fromcsv('S5 Window maxima',list(window_maxima()))
fromcsv('S3f Recheck',read('assignment_validation'))
auto=next(row for row in scan_choices(1e-4) if row[1]=='joint')
assert grids['PME',auto[2]]=='112' and auto[3]=='54'
comp=list(seven.comparisons())
study=[['Fixed benchmark',.9,147,.9,60,*[cost('A-21k',m)['mean'] for m in ('PME','ESP')]],
       ['Automatic PME inputs',.9,112,.9,54,auto[4],auto[5]]]
for row,label in [(comp[3],'Seven cutoffs at 0.9 nm'),(comp[-1],'Seven cutoffs, separate choices')]:
    study.append([label,*[row[key] for key in ('PME_nm','PME_N','ESP_nm','ESP_N','PME_ms','ESP_ms')]])
assert [round(r[-2]/r[-1],3) for r in study]==[1.580,1.100,.973,1.186]
import joint_tuning as second
t2,w2=second.validate()
rows1=[[*r,r[-2]/r[-1],5,'rank'] for r in study]
for lab,selected in [('First selections retimed',dict(zip(second.methods,second.previous))),('Refined search',w2)]:
    e,p=[selected[m] for m in second.methods]
    if e not in t2 or p not in t2:continue
    rows1.append([lab,p[1]/100,p[2],e[1]/100,e[2],t2[p].mean(),t2[e].mean(),t2[p].mean()/t2[e].mean(),5-e[3]%2,second.fields(e)['fit']])
import implementation_controls as ctl
impl_times=ctl.times()
for a,tag in [('A','Selected settings retimed')]:
    p,e=[impl_times[k].mean() for k in [a,'D']]
    rows1.append([tag,.70,84,.60,90,p,e,p/e,4,'charge'])
import fixed_grid as fg
match,=[v for v in fg.stats() if v['ESP_grid']==80]
rows1.insert(1,['Below PME joint error',.90,147,.90,80,match['PME_ms'],match['ESP_ms'],match['speedup'],5,'rank'])
tab('Table 1 A21',['comparison','PME_nm','PME_N','ESP_nm','ESP_N','PME_ms','ESP_ms','PME_over_ESP','ESP_induced_pair_P','ESP_fit'],rows1)
def scope_evidence():
    original=list(screen_data())
    first=seven.screened()
    refined=second.validate_screen('initial')
    timings={1:(1,50000),7:(2,100),8:(2,100)}
    for i,item in enumerate(rows1,1):
        row=dict(row=i,condition=item[0],screen_frames=5 if i<=5 else 15,references=1 if i<=3 else 2)
        for m,(rc,n) in zip(['PME','ESP'],[item[1:3],item[3:5]]):
            if i<=3:
                ys=[max(z[k] for k in MET) for z in original if z['study']=='mesh' and z['method']==m and int(z['grid'])==n]
                assert len(ys)==5
                peak=max(ys)
            else:
                if i<=5:trial=first[m,round(rc*10),n,int(m=='PME')]
                else:trial=refined[m,round(rc*100),n,3 if m=='ESP' and i>=7 else 0]
                peak=max(second.maxima(trial)[:2])
            row[m+'_peak']=peak
        row.update(PME_ms=item[5],ESP_ms=item[6],throughput_ratio=item[7])
        row['trajectory_pairs'],row['ps_per_trajectory']=timings.get(i,(None,None))
        row.update(ESP_grid_percent=100*(item[4]/item[2])**3,timings_per_method=5 if i in (1,8) else 3)
        yield row
fromcsv('Table 1 Evidence',list(scope_evidence()))
import threshold_replay as tr
near_test=tr.archived()
fromcsv('S7 Borderline pairs',near_test)
fromcsv('S7 Failure counts',list(tr.summary(near_test)))
fromcsv('GPU checks',list(second.profile_check()))
fromcsv('5 CPU GPU',list(second.verify_cpu()))
fromcsv('5 Eligibility',list(second.decision_counts()))
fromcsv('5 Screen',list(second.max_table('initial')))
fromcsv('5 Frames',list(second.frames('initial')))
fromcsv('5 Reference checks',list(second.ref_maxima('initial'))+list(second.ref_maxima('holdout')))
fromcsv('5 Timings',list(second.timings()))
fromcsv('5 Pilot groups',list(second.groups()))
fromcsv('5 Width screen',list(second.width_effect()))
import target_sensitivity as sens
sens.verify()
fromcsv('Fig S5 Widths',list(sens.change()))
fromcsv('Fig S5 Targets',sens.series())
from width_response import archived as width_data
fromcsv('5 Change in width',width_data())
from cross_operators import archived as crossed
from water_outputs import differences, preparation
fromcsv('S5 Split and window',crossed())
from dual_response import archived as dual_data
from cross_width import archived as shared_rules
fromcsv('S5 Opposite channels',dual_data())
from force_vectors import archived as verify_new
full_vector,omitted=verify_new()
fromcsv('S5 Output vectors',full_vector)
fromcsv('S5 Omitted term',omitted)
fromcsv('5b Shared assignment',shared_rules())
import window_origin as wo
paired_origins=list(wo.pairs())
fromcsv('5b Origin pairs',paired_origins)
fromcsv('5b Origin maxima',list(wo.maxima(paired_origins)))
fromcsv('S8 Energy reuse',list(wo.reuse()))
import endpoint_energy
endfits, restarts = endpoint_energy.endpoints()
fromcsv('S8 NPT endpoints',endfits)
fromcsv('S9 Long preparation',list(endpoint_energy.preparation()))
fromcsv('S8 Restarts',restarts)
fromcsv('S8 Two ns windows',list(endpoint_energy.blocks()))
import water_statistics
fromcsv('S8 Block dispersion',list(water_statistics.drift_stats()))
fromcsv('3f Pair temperatures',list(water_statistics.temperatures()))
fromcsv('S11 D dispersion',list(water_statistics.spread()))
import signed_drift
fromcsv('S11 Signed drift',list(signed_drift.compare()))
fromcsv('S11 HIPPO protocol',list(signed_drift.protocol()))
quarter=list(signed_drift.quarter_ns())
fromcsv('S11 Quarter ns',quarter)
fromcsv('S11 Signs',list(signed_drift.signs(quarter)))
fromcsv('S11 First part',list(signed_drift.initial_parts(quarter)))
import static_gaps
fromcsv('S12 Energies',list(static_gaps.energies()))
fromcsv('S12 Differences',list(static_gaps.pairs()))
fromcsv('S12 Maxima',list(static_gaps.summary()))
import run_linkage
fromcsv('S7 Run linkage',list(run_linkage.linkage()))
fromcsv('S7 Same job',list(run_linkage.same_job()))
import paired_energy
energy_rows=paired_energy.collect()
fromcsv('S10 Omit pair',list(paired_energy.paired_omissions(energy_rows[0])))
for sheet, energy_records in zip(['S10 Pairs','S10 Fits','S10 Segments'],energy_rows):
    fromcsv(sheet,energy_records)
def fit_pairs():
    s=second.validate_screen('initial')
    for k in second.settings():
        if k[0]!='ESP' or k[3]>1:continue
        q=second.fields(k)
        x,y=(second.maxima(s[k[:3]+(l,)]) for l in (k[3],k[3]+2))
        yield dict(rc_nm=q['rc_nm'],N=q['N'],uu=5-k[3],rank_force=x[0],charge_force=y[0],
                   rank_dipole=x[1],charge_dipole=y[1],force_ratio=y[0]/x[0],dipole_ratio=y[1]/x[1])
pairs=list(fit_pairs())
assert len(pairs)==16 and all(max(v['force_ratio'],v['dipole_ratio'])<1. for v in pairs)
assert sum(v['force_ratio']<1. for v in second.width_effect())==6
assert all(v['dipole_ratio']>1. for v in second.width_effect())
fromcsv('5a Fit pairs',pairs)
fromcsv('5 Molecular net forces',list(differences()))
fromcsv('5 Momentum removal',list(preparation()))
fromcsv('5 Finalists',list(second.summary()))
fromcsv('5 Omit block',list(second.ratios()))
fromcsv('5 Time ratios',list(second.contrasts()))
fromcsv('5 Width pairs',list(second.comparison('pilot'))+list(second.comparison('full')))
def order_times():
    for rec in second.rows('profile'):
        items={k:np.array(a) for k,a in rec['records'].items() if k.startswith('initial_induced_')}
        assert len(items)==5 and all(v.shape==(32,) for v in items.values())
        key=second.key(rec)
        where='after' if key[0]=='ESP' and key[3]%2 else 'before'
        for j in range(32):
            yield dict(**second.fields(key),evaluation=j+101,when=where,
                **{k:d[j] for k,d in items.items()},sum_ms=sum(d[j] for d in items.values()))
fromcsv('5d Convolution timing',list(order_times()))
fromcsv('5 Components',list(second.profiles(True)))
fromcsv('5 Profile samples',list(second.profiles()))
fromcsv('5 Holdout',list(second.frames('holdout')))
fromcsv('5 Paired checks',list(second.paired_errors()))
fromcsv('5 NVE fits',list(second.nve_summary()))
tab('5 NVE energy',['method','seed','ps','kJ_mol_cell'],[(r['k'][0],r['seed'],i,v) for r in second.rows('nve') for i,v in enumerate(r['energies'])])
fromcsv('S4 Target sensitivity',list(seven.target_variation()))
fromcsv('S4b Omit block',list(seven.omissions()))
fromcsv('S4cd Validation',list(seven.maxima('holdout')))
fromcsv('S4 Frames',list(seven.measurements()))
fromcsv('S4 Reference shifts',list(seven.reference_shifts()))
fromcsv('S4 Trajectories',list(seven.trajectories()))
import origin_response as oc
import relative_origin as rel
import split_origin as spt
import finalist_controls as fc
from water_outputs import torques
fromcsv('5 Molecular torque',list(torques()))
origin=rel.archived()
fromcsv('6a Offsets',[dict(**a,aligned_axes=int(2*sum(float(a[j]) for j in ('dx','dy','dz')))) for a in origin])
fromcsv('6a Offset summary',list(rel.summary(origin)))
response=oc.archived()
fromcsv('S5 Dipole errors',response)
fromcsv('S5 Origin summary',list(oc.summary(response)))
import offset_references as refcheck
offset_replay=refcheck.archived()
fromcsv('6a Additional refs',offset_replay)
fromcsv('6a Failure counts',list(refcheck.summary(offset_replay)))
import axis_addition as addition
fromcsv('6 Axis terms',list(addition.coefficients(origin)))
axis_cases=list(addition.comparisons(origin,response))
fromcsv('6 Axis test',axis_cases)
fromcsv('6 Axis summary',list(addition.summary(axis_cases)))
extra=spt.archived()
fromcsv('S5 Origins by split',extra)
fromcsv('S5 Split summary',list(spt.summary(extra)))
follow=fc.archived()
fromcsv('S7 All settings',follow)
fromcsv('S7 All summary',list(fc.maxima(follow)))
fromcsv('Archive implementations',list(ctl.summary()))
fromcsv('Archive timings',list(ctl.timings()))
fromcsv('Archive comparisons',list(ctl.contrasts()))
fromcsv('S7 Controls errors',list(ctl.errors()))
fromcsv('S7 Controls paired',list(ctl.differences()))
fromcsv('S7 Controls derivatives',list(ctl.gradients()))
fromcsv('S7 Controls profiles',list(ctl.profiles()))
fromcsv('S7 Controls mean profiles',list(ctl.profiles(True)))
tab('2c Fixed A21',['method','grid','ms_step','max_force','max_dipole'],
    [(m,g,cost('A-21k',m)['mean'],*[err('A-21k',m)[k] for k in MET]) for m,g in [('PME',147),('ESP',60)]])
cuts=sorted({v[k] for _,_,_,v in sweep() for k in MET}|{1.25e-5,1.30e-5,1.33e-5,8e-5,1e-4,1.2e-4,1.45e-4})
tab('S2f Targets',['target_inclusive','test','PME_input_tol','ESP_N','PME_ms','ESP_ms','PME_over_ESP'],
    (choice for cut in cuts for choice in scan_choices(cut)))
from audit_c5 import output_changes,anchor_times,anchored_choices
fromcsv('4a Bounds',list(output_changes()))
fromcsv('S2f Controls',list(anchor_times()))
fromcsv('S2f Normalized',[v for tau in [1e-4,1.33e-5] for v in anchored_choices(tau)])
fromcsv('S2f Deletions',[v for tau in [1e-4,1.33e-5] for v in omissions(tau)])
tab('S9ab Accuracy',['case','method','affected_force','induced_dipoles','total_force','max_joint_over_target'],[(c,m,*[err(c,m)[k] for k in MET+['total_force']],max(err(c,m)[k] for k in MET)*1e4) for c in SETS for m in ['PME','ESP']])
rows=[]
for c in A+H+['L1','L1-pme0.9','L1-c0.9']:
    p,e=[cost(c,m) for m in ['PME','ESP']]
    pr,er=[records(c,m) for m in (['PME_0p7','C5-hermite'] if c in H else ['PME','ESP'])]
    match=sorted(pr.keys()&er.keys())
    a=np.array([pr[k] for k in match]);b=np.array([er[k] for k in match])
    loo=(a.sum()-a)/(b.sum()-b)
    rows.append((c,p['n'],p['mean'],p['sd'],e['n'],e['mean'],e['sd'],p['mean']/e['mean'],len(a),a.mean()/b.mean(),np.std(loo)*np.sqrt(len(loo)-1)))
tab('2cd Rates',['case','n_PME','ms_PME','sd_PME','n_ESP','ms_ESP','sd_ESP','ratio_means','n_matched','matched_ratio','jackknife_SE'],rows)
fromcsv('2c Sensitivity',[matched_results(c) for c in A+H+['L1','L1-pme0.9','L1-c0.9']])
fromcsv('2b Breakdown',list(fft_decomposition()))
tab('2b FFT',['case','method','mesh','fft_ms_per_eval','kernel_ms_per_eval','FFT_percent'],
    [(c,m,r['mesh'],r['fft_ms_per_evaluation'],r['kernel_ms_per_evaluation'],100*r['fft_share']) for c in A[1:] for m,r in R['amoeba_profile'][c].items() if m in ['ESP','PME']])
tab('3ab Energy',['arm','time_ns','delta_J_mol_atom','fit_J_mol_atom','slope_J_mol_ns_atom'],
    ((arm,tt,z,v,s) for arm,t,y,s,fit in energy() for tt,z,v in zip(t[::50],y[::50],fit[::50])))
tab('3e Structure',['case','r_nm','ESP_minus_PME_gOO'],[(c,x,z) for c in ['A-21k','H-21k'] for x,z in zip(*distribution(c))])
import short_nve
fromcsv('S9 100 ps fits',list(short_nve.short_fits()))
import trajectory_audit
fromcsv('S7 L1 runs',list(trajectory_audit.l1()))
fromcsv('7ghi Omit pair',list(trajectory_audit.leave_one_pair()))
fromcsv('S9 Paired energy',list(trajectory_audit.paired()))
import diffusion_replay
import hippo_coulomb_score
fromcsv('S5 HIPPO Coulomb',hippo_coulomb_score.check())
curve=diffusion_replay.curves()
tab('3f Oxygen MSD',['lag_index',*curve],([i,*r] for i,r in enumerate(zip(*curve.values()))))
fromcsv('3f MSD fits',list(diffusion_replay.fits()))
fromcsv('3f Diffusion',read('diffusion_pairs_c5'))
fromcsv('3f Paired intervals',list(diffusion_replay.uncertainty()))
tab('3f Differences',['case','mean_difference','paired_SE'],[(c,*diff_stats(diffusion(c))) for c in ['A-21k','H-21k']])
from cutoff_analysis import solution,solution_errors,response,rank_check
fromcsv('7ab Protein timings',[{('in_7a' if k=='in_6a' else k):x for k,x in r.items()} for r in solution()])
fromcsv('7c Whole solution',list(solution_errors()))
fromcsv('7c Force weights',list(protein_weights()))
from cutoff_analysis import solution_limits
fromcsv('7c Peak bounds',list(solution_limits()))
import large_hippo
ref_changes,ref_bounds=large_hippo.verify()
fromcsv('S7 H171 references',ref_changes)
fromcsv('S8 Large water bounds',ref_bounds)
fromcsv('S7 Cutoff response',list(response()))
fromcsv('S2f Ranks',list(rank_check()))
from dispersion_phase import direction,diagnostic
fromcsv('S8 Directions',list(direction()))
fromcsv('S8 D6 shift',list(diagnostic()))
from rigid_water import rigid
fromcsv('S8 Rigid water',list(rigid()))
tab('7def Protein',['metric','method','replica','block_centre_ns','mean'],((q,m,i,v,z) for q,m,i,_,t,b in appblocks() for v,z in zip(t,b)))
fromcsv('Scan bounds',list(screen_data()))
tab('S7 Groups',['case','method','group','metric','max_RRMS','above_target_out_of_5'],
    [(c,m,g,k,sub(c,m,k,g).max(),(sub(c,m,k,g)>1e-4).sum()) for c in ['L1','L1-c0.9'] for m in ['PME','ESP'] for g in ['system','water','protein','ions'] for k in MET])
fromcsv('Sensitivity',list(refinement()))
for name in ['hippo_levels','hippo_changes','reference_frames','scan_frames','timing_runs','timing_metadata','static_frames','other_frames','replica_pairs']:
    fromcsv(name,read(name))
for name,p in [('Reference checks','reference_checks'),('S6 FFT','fft'),('S6 Profiles','profiling_categories'),('S7 Weights','window_comparison/windows'),('S7 Spectra','window_comparison/spectrum'),('S7 Alias','window_comparison/alias_proxy'),('S8 Short NVE','hippo_p5/short_nve_energy')]:
    fromcsv(name,load(p+'.csv'))
import mesh_energy as me
import replay_diagnostics as rd
import context_outputs
fromcsv('S7 Context outputs',list(context_outputs.evaluate()))
import precision_checks as prec
fromcsv('S5 P4 joins',list(prec.p4_joins()))
fromcsv('S7 Context ratios',list(prec.vector_changes()))
import record_contrasts as records_c5
fromcsv('S7 Common outputs',list(records_c5.path_comparisons()))
fromcsv('S7 Replay positions',list(records_c5.replay_positions()))
import context_bounds
fromcsv('S7 Context bounds',list(context_bounds.evaluate()))
import replay_devices
device_data=list(replay_devices.readings())
fromcsv('S7 Four devices',device_data)
fromcsv('S7 Device maxima',list(replay_devices.summary(device_data)))
fromcsv('2a Grids',list(me.benchmark_meshes()))
import paired_checks as pc
fromcsv('S2 Band raw',pc.fb.archived())
fromcsv('S2 Band pairs',list(pc.window_pairs()))
import fixed_split as fscheck
split_raw=fscheck.archived()
component_rows=list(fscheck.outputs(split_raw))
fromcsv('2gh Output ratios',component_rows)
fromcsv('2gh Joint ratios',list(fscheck.joint_ratios(component_rows)))
fromcsv('S2g Fixed spline',split_raw)
fromcsv('S2g Split pairs',list(fscheck.pairs(split_raw)))
fromcsv('S5 Squared terms',list(pc.contributions()))
import offset_diagnostics
offset_data=list(offset_diagnostics.paired())
fromcsv('S5 Offset pairs',offset_data)
fromcsv('S5 Offset counts',list(offset_diagnostics.groups(offset_data)))
def nyquist_faces():
    import static_particles as sp, seven_cutoffs as first, joint_tuning as second
    inputs=[('screen',sp.A/'frames.npz',5),('first',first.DATA/'holdout.npz',10),('second',second.DATA/'holdout.npz',20)]
    for stage,path,count in inputs:
        with np.load(path,allow_pickle=False) as f:
            boxes=f['box_vectors_nm']
        assert boxes.shape==(count,3,3)
        for i,B in enumerate(boxes):
            L=B[0,0]
            assert L>0
            np.testing.assert_array_equal(B,np.eye(3)*L)
            faces={f'q_{n}':np.pi*rc*n/L for rc,n in [(.9,60),(.9,80),(.6,90)]}
            assert min(faces.values())>18
            yield dict(batch=stage,zero_based_index=i,L_nm=L,q_cut=18,**faces)
fromcsv('S5 Nyquist',list(nyquist_faces()))
import dual_origin
unequal=dual_origin.archived()
fromcsv('S5 Unequal sources',unequal)
fromcsv('S5 Unequal ranges',list(dual_origin.summary(unequal)))
fromcsv('S7 Search errors',list(pc.searches()))
import search_coverage as sc
fromcsv('S7 Search coverage',list(sc.coverage()))
fromcsv('6ef Joint frames',list(sc.paired()))
fromcsv('S9c Paired errors',list(fg.paired_bounds()))
fromcsv('S9 Run order',list(fg.order_groups()))
fromcsv('S7 PME repeats',list(fg.control_spread()))
import fixed_grid_replay as fixedcpu
import fixed_grid_screen as fixedscreen
later_cpu=fixedcpu.archived()
fromcsv('S9d Later CPU',later_cpu)
fromcsv('S9d Screening CPU',fixedscreen.archived())
fromcsv('S9d Replay summary',list(fixedcpu.summaries(later_cpu)))
def ratio_records():
    for n in (72,80):
        for v in fg.paired_frames():
            if v['ESP_grid']!=n: continue
            yield dict(stage='GPU screen',frame=v['frame'],ESP_N=n,PME_N=147,force_ratio=v['ESP_force']/v['PME_force'],
                       dipole_ratio=v['ESP_dipole']/v['PME_dipole'],joint_ratio=v['error_ratio'])
    for stage,trial,key in [('CPU screen',fixedscreen.archived(),'cpu'),('CPU later',later_cpu,'common')]:
        def err2(r):return np.array([float(r[k+'_'+key]) for k in ('force','dipole')])
        ref={int(v['frame']):err2(v) for v in trial if int(v['N'])==147}
        for n in (72,80):
            for v in trial:
                if int(v['N'])!=n:continue
                j=int(v['frame'])
                a,b=err2(v),ref[j]
                yield dict(stage=stage,frame=j,ESP_N=n,PME_N=147,force_ratio=a[0]/b[0],dipole_ratio=a[1]/b[1],joint_ratio=max(a)/max(b))
checks2=list(ratio_records())
assert len(checks2)==60
for stage,low,count in [('GPU screen',2,5),('CPU screen',5,5),('CPU later',19,20)]:
    group=[v for v in checks2 if v['stage']==stage and v['ESP_N']==80]
    assert len(group)==count and sum(v['force_ratio']<1 for v in group)==low
    assert all(v['joint_ratio']<1 for v in group)
fromcsv('S9cd Ratios',checks2)
fromcsv('2f Paired steps',list(fg.paired_times()))
fromcsv('2ef Grid comparison',list(fg.stats()))
def a21_rows():
    scan,=[v for v in fg.stats() if v['ESP_grid']==80]
    for n in (60,80):
        for m in ('PME','ESP'):
            if n==60:
                benchmark=err('A-21k',m)
                z=[benchmark[k] for k in MET+['total_force']]
            else:
                z=[scan[m+'_max_'+k] for k in ('force','dipole','total')]
            yield dict(ESP_grid=n,PME_grid=147,method=m,source='S9ab Accuracy' if n==60 else '2ef Grid comparison',
                       frames=5,force=z[0],dipole=z[1],total=z[2],
                       panel_a=max(z[:2])*1e4,panel_b=z[2]*1e4)
fromcsv('S9ab A21 comparison',list(a21_rows()))
fromcsv('3cd Energy slopes',list(me.slopes()))
import energy_windows as win
segments=list(win.summary())
fromcsv('3cd All intervals',segments)
fromcsv('3cd Ranges',list(win.intervals(segments)))
fromcsv('S5 Angle criterion',list(me.evaluate(oc.archived())))
fit_cases=[v for v in extra if int(v['N'])==90 and v['scalar'] in ('charge','rank')]
assert len(fit_cases)==140
fromcsv('6b Fits',list(me.evaluate(fit_cases)))
fromcsv('6cd Joint thresholds',list(me.thresholds()))
fromcsv('6cd Passing counts',list(me.passing_intervals()))
fromcsv('6ef Paths',list(ctl.summary()))
import water_implementations as wimpl
water_rows=list(wimpl.evaluate())
fromcsv('6e Water outputs',water_rows)
fromcsv('6e Water summary',list(wimpl.summary(water_rows)))
fromcsv('S7 Projection',list(wimpl.net_projection()))
def fixed_limit():
    for q in ctl.summary():
        limit=max(q['max_force'],q['max_dipole'])
        yield dict(arm=q['arm'],ms=q['mean_ms'],force=q['max_force'],dipole=q['max_dipole'],
                   min_joint=limit,passes_0p00009=bool(limit<=9.e-5),passes_0p0001=bool(limit<=1.e-4))
fromcsv('S7 Fixed paths',list(fixed_limit()))
fromcsv('6ef Timings',list(ctl.timings()))
def plotted_six():
    for arm in 'ABGCFE':
        x,y=impl_times[arm],impl_times['D']
        assert len(x)==len(y)==5 and (arm+'D' in ctl.PAIRS)==(arm!='C')
        yield dict(label=arm,planned=arm+'D' in ctl.PAIRS,reference_ms=x.mean(),D_ms=y.mean(),
                   D_over_reference=x.mean()/y.mean(),D_faster=int(sum(y<x)),
                   **{'block'+str(i+1):v for i,v in enumerate(x/y)})
fromcsv('6f Plotted ratios',list(plotted_six()))
def transfer_ratios():
    for k in 'CFEDBG':
        x,y=impl_times['A'],impl_times[k]
        partial=[np.delete(x,j).mean()/np.delete(y,j).mean() for j in range(len(x))]
        yield dict(arms='A'+k,display_label=dict(C='5, 32',F='5, 32*',E='4, 32',D='4, 4',B='Reuse',G='Reuse*')[k],
             ratio=x.mean()/y.mean(),low=min(x/y),high=max(x/y),
             omit_min=min(partial),omit_max=max(partial),planned_pair=('A'+k in ctl.PAIRS),
             **{'block'+str(j+1):v for j,v in enumerate(x/y)})
fromcsv('6f Ratios',list(transfer_ratios()))
def direct_ratios():
    for arm,name in zip('ABG',['Original','Modified','Modified*']):
        assert arm+'D' in ctl.PAIRS
        p,e=impl_times[arm],impl_times['D']
        assert len(p)==len(e)==5
        yield dict(arms=arm+'D',display_label=name,PME_grid=84,ESP_grid=90,
                   PME_ms=p.mean(),ESP_ms=e.mean(),ratio=p.mean()/e.mean(),
                   low=min(p/e),high=max(p/e),benchmark=arm=='A',
                   **{'block'+str(i+1):q for i,q in enumerate(p/e)})
fromcsv('6f Direct ratios',list(direct_ratios()))
def window_ratio():
    x,y=impl_times['F'],impl_times['D']
    assert len(x)==len(y)==5 and 'FD' in ctl.PAIRS
    return dict(arms='FD',F_points=5,D_points=4,F_threads=32,D_threads=4,
                grid=90,F_ms=x.mean(),D_ms=y.mean(),ratio=x.mean()/y.mean(),
                low=min(x/y),high=max(x/y),D_faster=int(sum(x>y)),
                **{'block'+str(i+1):v for i,v in enumerate(x/y)})
fromcsv('6f Window control',[window_ratio()])
def schedules():
    positions={'C':'before','D':'after','F':'omitted'}
    for a,b in ['CD','FD','CF']:
        x,y=impl_times[a],impl_times[b]
        assert len(x)==len(y)==5
        yield dict(arms=a+b,planned=a+b in ctl.PAIRS,first_convolution=positions[a],
                   second_convolution=positions[b],first_ms=x.mean(),second_ms=y.mean(),
                   ratio=x.mean()/y.mean(),gain_pct=100*(x.mean()/y.mean()-1),faster=int(sum(x>y)),
                   **{'block'+str(i+1):v for i,v in enumerate(x/y)})
fromcsv('6f Schedules',list(schedules()))
fromcsv('S7 Net box force',list(rd.sums()))
fromcsv('S7 Replay check',list(rd.replay()))
fromcsv('S7 Continuous',list(rd.continuous()))
def file_digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(2**20),b''):h.update(chunk)
    return h.hexdigest()
tab('File index',['relative to source_data','SHA256'],
    [(str(p.relative_to(DIR.parent)),file_digest(p)) for p in sorted(DIR.parent.rglob('*')) if p.is_file() and not p.name.startswith('.') and p.suffix!='.pyc' and '__pycache__' not in p.parts])
book['File index'].column_dimensions['A'].width=62
book['File index'].column_dimensions['B'].width=72
book['Read me'].column_dimensions['B'].width=65
book['Read me'].column_dimensions['C'].width=100
for sh in book:
    for k,cell in enumerate(sh[1],1):
        if str(cell.value).lower() in ['record','source','sha256','state_sha256','system_sha256','driver_sha256','run','source record','profile']:
            sh.column_dimensions[get_column_letter(k)].width=65
book.save(DIR.parents[1]/'Source_Data.xlsx')
print('Source Data',len(book.sheetnames),'sheets')
book.close()
