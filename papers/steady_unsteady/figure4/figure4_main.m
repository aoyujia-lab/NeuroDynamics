function figure4_main(options)
% Figure 4. Canonical HRF residuals, activation and beta–PSD associations.
arguments
    options.Recalculate (1,1) logical = false
    options.Plot (1,1) logical = true
end
%% Setup
paper = fileparts(fileparts(mfilename('fullpath')));
addpath(paper);
setup_paths();
P = figure_setup();
panel_root = P.results.panels;

%% Analysis
recalculate = options.Recalculate;
R = figure4_uestc_residual(P,recalculate);
cohort = preprocess_hznu();
[HZ,hrfFile] = hznu_hrf_inputs(P,cohort,recalculate);
figure4_hznu_source(HZ,fullfile(cohort.out,'source_tables'),1);
[activation, coupling] = figure4_uestc_beta_psd(R,1,1);

U = readtable(fullfile(P.results.revision,'figure3_psc_recorded_onsets','wholebrain_condition_statistics.tsv'), ...
    'FileType','text','Delimiter','\t','TextType','string');
U = U(U.Contrast=="Steady_minus_RestS",:);
H = readtable(fullfile(fileparts(hrfFile),'residual_PSD_wholebrain_statistics.tsv'), ...
    'FileType','text','Delimiter','\t','TextType','string');
H=H(H.Displayed==1,:);
H.Estimate=H.Run_minus_Rest;
H.CI_low=H.CI95_low;
H.CI_high=H.CI95_high;
metrics=["residual_PSD_task_0p0172","deviation_task_0p0172","PLE_background","PLE_exponent"];
runs=1:6;

out = fullfile(P.results.figure_data,'Figure4','Main','Canonical');
if ~isfolder(out), mkdir(out); end
writetable(H,fullfile(out,'HZNU_Run1_to_6_statistics.tsv'),'FileType','text','Delimiter','\t');

writetable(activation,fullfile(out,'UESTC_canonical_activation_statistics.tsv'),'FileType','text','Delimiter','\t');
writetable(coupling,fullfile(out,'UESTC_canonical_beta_PSD_statistics.tsv'),'FileType','text','Delimiter','\t');
write_figure4_steady_tables(R,out);

source=fullfile(P.results.revision,'figure3_psc_recorded_onsets');
copy_figure_tables(source,out,["wholebrain_condition_statistics.tsv","ROI_condition_statistics.tsv", ...
    "subject_condition_values.tsv","Figure4_condition_methods.txt"]);
source=fileparts(hrfFile);
target=fullfile(out,'HZNU_statistics');
copy_figure_tables(source,target,["*.tsv","methods.txt"]);

%% Visualization
if ~options.Plot, return; end
out = fullfile(panel_root,'Figure4','Main','Canonical');
draw_figure4("main",R,HZ,U,H,activation,coupling,metrics,runs,out);
end
