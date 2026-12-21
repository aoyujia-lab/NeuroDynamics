function figure5_supplement(varargin)
% S16–17. UESTC classification details and HZNU/ZJU replication.
%% Setup
paper=fileparts(fileparts(mfilename('fullpath')));
addpath(paper);
setup_paths();
[P,paths,options]=figure5_setup(varargin{:});
if options.PlotsOnly
    draw_figure5_panels(paths,paths.panel_root,"supplement");
    return;
end
C=params_main();
out=paths.supplement;
tasks=options.Tasks;
all_tasks=any(tasks=="all");
if ~isfile(paths.main_cache)
    main_options = options;
    main_options.Plot = false;
    main_options.Tasks = "classification";
    figure5_main(main_options);
end
%% Analysis
load(paths.main_cache,'R');
check_spectral_settings(R.config,C,paths.main_cache);
if any(tasks=="rt")
    figure5_rt_statistics(R,P,paths,options);
end
if options.Heatmaps, figure5_rt_cv_heatmaps(R,paths,options); end
if ~all_tasks && ~any(ismember(tasks,["export","classification"])), return; end
C.ml=R.settings.ml;
bands=R.settings.band_names;
conditions=R.settings.conditions;
uestc=R.svm;
%% Replication SVM, on the same PSC spectra and scan pair as Figure 2
H=params_hznu();
Z=params_zju();
Z.linear_detrend=C.psd.linear_detrend;
cohort=preprocess_hznu();
H.data_dir=char(cohort.paired);
Z.data_dir=fullfile(P.data.replication_roi_psc,Z.name);
hz=figure5_checkpoint(fullfile(paths.checkpoints,'hznu_classification_paired24.mat'),{1,H,C.ml}, ...
    @() figure5_replication_result(H));
zj=figure5_checkpoint(fullfile(paths.checkpoints,'zju_classification_all_rois.mat'),{1,Z,C.ml}, ...
    @() figure5_replication_result(Z));
assert(numel(hz.subjects)==24,'Expected 24 HZNU Rest and Run 1 pairs.');
zjuFile=project_location('STEADY_UNSTEADY_ZJU_PREDICTIONS',fullfile(paper,'figure5','inputs','zju_predictions.tsv'));
hznu_auc(hz,cohort.out,zjuFile);
save(fullfile(cohort.out,'svm.mat'),'hz');
hznu=hz.models; hznu_subjects=hz.subjects; hznu_bins=hz.bins;
zju=zj.models; zju_subjects=zj.subjects; zju_bins=zj.bins;
replication=[hznu zju];
rep_labels={'HZNU ~0.0172 Hz','ZJU 0.05 Hz','ZJU 0.01–0.04 Hz'};
rep_conditions={'Rest','Task'};

uestc_group = struct('models',{uestc},'names',{bands},'conditions',{conditions});
replication_group = struct('models',{replication},'names',{rep_labels},'conditions',{rep_conditions});
write_figure5_classification_tables(uestc_group,replication_group, ...
    {hznu_subjects,zju_subjects,zju_subjects},[hznu_bins zju_bins],out);

if ~isfile(fullfile(paths.main,'classification_predictions.tsv')) || ...
        ~isfile(fullfile(paths.main,'A_mean_FD_LOSO_predictions.tsv'))
    main_options = options;
    main_options.Plot = false;
    main_options.Tasks = "classification";
    figure5_main(main_options);
end
if options.AlphaSweep || all_tasks, export_figure5_alpha(R,paths,options); end
run_figure5_resampling(paths,"supplement");

%% Visualization
if options.Plot && (all_tasks || any(tasks=="export"))
    draw_figure5_panels(paths,paths.panel_root,"supplement");
end
end
