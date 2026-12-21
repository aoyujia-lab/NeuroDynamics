function figure4_supplement(options)
% S14–15. Flexible HRF and Unsteady contrasts, plus sinusoid projection.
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
figure4_sinusoid();
% Load or fit the shared canonical and flexible estimates.
R = figure4_uestc_residual(P,options.Recalculate);
cohort = preprocess_hznu();
HZ = hznu_hrf_inputs(P,cohort,options.Recalculate);
figure4_hznu_source(HZ,fullfile(cohort.out,'source_tables'),2);
hznu_sinusoid(HZ.R,fullfile(panel_root,'Figure4','Supplement','S14C'),options.Plot);
[steady_activation, steady_coupling] = figure4_uestc_beta_psd(R,1,2);
[canonical_activation, canonical_coupling] = figure4_uestc_beta_psd(R,2,1);
[flexible_activation, flexible_coupling] = figure4_uestc_beta_psd(R,2,2);

U = readtable(fullfile(P.results.revision,'figure3_psc_recorded_onsets','wholebrain_condition_statistics.tsv'), ...
    'FileType','text','Delimiter','\t','TextType','string');
U = U(U.Contrast=="Unsteady_minus_RestU",:);

out = fullfile(P.results.figure_data,'Figure4','Supplement');
flex = fullfile(out,'Flexible');
unsteady = fullfile(out,'Unsteady');
if ~isfolder(flex), mkdir(flex); end
if ~isfolder(unsteady), mkdir(unsteady); end
writetable(steady_activation,fullfile(flex,'UESTC_flexible_activation_statistics.tsv'),'FileType','text','Delimiter','\t');
writetable(steady_coupling,fullfile(flex,'UESTC_flexible_beta_PSD_statistics.tsv'),'FileType','text','Delimiter','\t');
writetable(canonical_activation,fullfile(unsteady,'UESTC_Unsteady_canonical_activation_statistics.tsv'),'FileType','text','Delimiter','\t');
writetable(canonical_coupling,fullfile(unsteady,'UESTC_Unsteady_canonical_beta_PSD_statistics.tsv'),'FileType','text','Delimiter','\t');
writetable(flexible_activation,fullfile(unsteady,'UESTC_Unsteady_flexible_activation_statistics.tsv'),'FileType','text','Delimiter','\t');
writetable(flexible_coupling,fullfile(unsteady,'UESTC_Unsteady_flexible_beta_PSD_statistics.tsv'),'FileType','text','Delimiter','\t');
source=fullfile(P.results.revision,'figure3_psc_recorded_onsets');
copy_figure_tables(source,out,["wholebrain_condition_statistics.tsv","ROI_condition_statistics.tsv", ...
    "subject_condition_values.tsv","Figure4_condition_methods.txt"]);

%% Visualization
if ~options.Plot, return; end
out = fullfile(panel_root,'Figure4','Supplement');
draw_figure4("supplement",R,HZ,U,steady_activation,steady_coupling, ...
    canonical_activation,canonical_coupling,flexible_activation,flexible_coupling,out);
end
