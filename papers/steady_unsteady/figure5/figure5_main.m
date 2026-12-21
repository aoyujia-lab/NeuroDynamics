function figure5_main(varargin)
% Figure 5. Select classification, RT, Unsteady RT, incremental RT or identification with Tasks.
%% Setup
paper=fileparts(fileparts(mfilename('fullpath')));
addpath(paper);
setup_paths();
[P,paths,options]=figure5_setup(varargin{:});
if options.PlotsOnly
    draw_figure5_panels(paths,paths.panel_root,"main");
    return;
end
C = params_main();
F = params_figure5(C);
C.ml = F.ml;
out=paths.main;
result_file=paths.main_cache;
F.glm_file=fullfile(paths.checkpoints,'canonical_glm_features_recorded_onsets.mat');
tasks=options.Tasks;
all_tasks=any(tasks=="all");
manuscript=all_tasks || any(tasks=="export");

%% Analysis
% Fit or load the participant-level models.
if ~isfile(result_file)
    rng(F.seed);
    R=prepare_figure5_features(P,C,F);
    for band=1:4
        timer=tic;
        R.svm{band}=loso_svm(R.psd(band).power_roi);
        fprintf('SVM %s: accuracy %.3f, macro AUC %.3f, %.1f s\n', ...
            F.band_names{band},R.svm{band}.metrics.acc,R.svm{band}.metrics.macro_AUC,toc(timer));
    end
    save(result_file,'R','-v7.3');
else
    load(result_file,'R');
end
check_spectral_settings(R.config,C,result_file);
assert(isequal(R.settings.feature_names,F.feature_names) && ...
    isequal(R.settings.ml.enet_kfold,F.ml.enet_kfold) && ...
    isequal(R.settings.ml.enet_repeat,F.ml.enet_repeat), ...
    'Figure 5 cache has different feature or CV settings: %s.',result_file);
% Store the exact fold inputs for the separate, expensive refitting test.
if manuscript || any(tasks=="classification")
    save_svm_inputs(R,paths.supplement);
end
if all_tasks || any(tasks=="unsteady")
    figure5_rt_statistics(R,P,paths,options,false,"Unsteady");
end
if all_tasks || any(tasks=="incremental")
    figure5_rt_statistics(R,P,paths,options,true);
end
if manuscript || any(tasks=="identification")
    cohort = preprocess_hznu();
    F.hznu.data_dir = char(cohort.complete);
    [~,F.hznu.glm_file] = hznu_hrf_inputs(P,cohort,false);
    identity = figure5_identity_inputs(F,fullfile(paths.checkpoints,'identity_complete20.mat'));
    R.identity=identity.result;
    I=R.identity;
    archive=fullfile(cohort.out,'identification');
    if ~isfolder(archive), mkdir(archive); end
    save(fullfile(archive,'I.mat'),'I','-v7');
    figure5_hznu_source(R.identity,fullfile(cohort.out,'source_tables'));
    write_figure5_tables(R,out);
    if ~manuscript, run_figure5_resampling(paths,"identification"); end
    figure5_identification_stats(R.identity,identity.frequency_patterns,out, ...
        fullfile(paths.checkpoints,'identification_complete20'),options);
end
if manuscript || any(tasks=="rt")
    figure5_rt_statistics(R,P,paths,options);
end
if ~manuscript && any(tasks=="classification")
    write_figure5_tables(R,out);
    figure5_fit_fd_baseline(P,C,out);
    run_figure5_resampling(paths,"classification");
end
if ~manuscript, return; end
figure5_fit_fd_baseline(P,C,out);
run_figure5_resampling(paths,"main");

%% Visualization
if options.Plot
    draw_figure5_panels(paths,paths.panel_root,"main");
end
end

function save_svm_inputs(R,folder)
out=fullfile(folder,'Blocked_SVM');
if ~isfolder(out), mkdir(out); end
file=fullfile(out,'UESTC_Figure4A_inputs.mat');
features=zeros(141,360,4);
reference_macro_auc=zeros(1,4);
for k=1:4
    features(:,:,k)=R.svm{k}.data.X;
    reference_macro_auc(k)=R.svm{k}.metrics.macro_AUC;
end
labels=R.svm{1}.data.y;
participant_id=R.svm{1}.data.subj_id;
band_names=R.settings.band_names;
% A matching file must keep its original bytes for the permutation checkpoint.
if isfile(file)
    old=load(file,'features','labels','participant_id','reference_macro_auc');
    assert(isequal(features,old.features) && isequal(labels,old.labels) && ...
        isequal(participant_id,old.participant_id) && ...
        max(abs(old.reference_macro_auc(:)-reference_macro_auc(:)))<1e-10, ...
        'Use a separate output directory for different SVM inputs.');
else
    save(file,'features','labels','participant_id','band_names','reference_macro_auc','-v7');
end
end
