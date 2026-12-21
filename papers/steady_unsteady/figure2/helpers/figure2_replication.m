function figure2_replication(P, main, panels, recalculate, do_plot, HZ)
% Run 1 and all six runs have distinct physiology-adjusted cohorts.
%% Analysis
parent = fullfile(P.results.revision,'figure2_raw_and_ple');
out = fullfile(parent,'frequency_supplement');
if ~exist(out,'dir'), mkdir(out); end
cache = fullfile(out,'replication_adjusted_24_20.mat');
if isfile(cache) && ~recalculate
    loaded = load(cache,'replication','hznu_sessions');
    recalculate = ~isfield(loaded.replication(1).stats.meta,'power_scale') || ...
        ~strcmp(loaded.replication(1).config.data_dir,HZ.paired) || ...
        ~strcmp(loaded.hznu_sessions.config.data_dir,HZ.complete);
end
if recalculate || ~isfile(cache)
    configs = {params_hznu(),params_zju()};
    for i = 1:numel(configs)
        C = configs{i};
        C.linear_detrend = main.psd.linear_detrend;
        C.method=string(main.psd.method);
        if C.method~="periodogram", C.matched_names={}; end
        C.data_dir = fullfile(P.data.replication_roi_psc,C.name);
        if strcmp(C.name,'HZNU'), C.data_dir = char(HZ.paired); end
        if ~main.data.GSR, C.signal_field = 'roisignals_noGSR'; end
        replication(i) = analyse_psd_replication(C);
    end
    hznu_sessions = struct();
else
    replication = loaded.replication;
    hznu_sessions = loaded.hznu_sessions;
end
H=replication(1).config;
H.data_dir=char(HZ.complete);
H.sessions=arrayfun(@(run) sprintf('ses-%d',run),1:7,'UniformOutput',false);
current=params_hznu();
H.run_qc_exclusions=current.run_qc_exclusions;
if ~isfield(hznu_sessions,'session_eligible') || ~isequal(hznu_sessions.session_eligible, ...
        hznu_run_eligibility(H,hznu_sessions.subjects,H.sessions(2:end)))
    hznu_sessions=analyse_psd_replication(H,true);
end

% Refresh group inference from the existing participant-level metrics.
for i=1:numel(replication)
    replication(i).stats=resample_psd_statistics(replication(i).stats);
    for w=1:numel(replication(i).matched)
        replication(i).matched(w).stats=resample_psd_statistics(replication(i).matched(w).stats);
    end
end
replication=joint_replication_brain_fdr(replication);
for i=1:numel(hznu_sessions.session_stats)
    if ~isempty(hznu_sessions.session_stats{i})
        hznu_sessions.session_stats{i}=resample_psd_statistics(hznu_sessions.session_stats{i});
    end
end
assert(numel(replication(1).subjects)==24 && numel(hznu_sessions.subjects)==20 && ...
    all(hznu_sessions.session_eligible,'all'),'Unexpected HZNU cohorts.');
save(cache,'replication','hznu_sessions','-v7.3');

%% Whole-brain and ROI statistics
brain_rows = {};
roi_rows = {};
for i = 1:numel(replication)
    R = replication(i);
    S = R.stats;
    [labels, brain, roi] = replication_measures(S);
    for m = 1:numel(labels)
        a = brain{m}.pair;
        brain_rows(end+1,:) = summary_row(R,'Full',labels{m},a,a.p_perm_fdr,R.scan_lengths);
        for k = 1:R.config.nROI
            roi_rows(end+1,:) = {R.config.name,labels{m},k,-roi{m}.t_lmm(k), ...
                roi{m}.p_perm(k),roi{m}.p_perm_fdr(k),roi{m}.df(k)};
        end
    end
    for w = 1:numel(R.matched)
        [~, matched] = replication_measures(R.matched(w).stats);
        for m = 1:numel(labels)
            brain_rows(end+1,:) = summary_row(R,R.matched(w).name,labels{m}, ...
                matched{m}.pair,R.matched_q(w,m),[R.matched_length R.matched_length]);
        end
    end
end
T = cell2table(brain_rows,'VariableNames',{'Dataset','Analysis','Metric','TaskMinusRest', ...
    'CI_low','CI_high','LMM_t','p_permutation','q_permutation','nSubjects', ...
    'Rest_N_min','Rest_N_max','Task_N_min','Task_N_max','NFFT','Delta_f_Hz','LMM_df'});
figure2_hznu_spectra(HZ,main,replication(1),hznu_sessions,T);
writetable(T,fullfile(out,'replication_wholebrain_statistics_joint_FDR.tsv'),'FileType','text','Delimiter','\t');
T = cell2table(roi_rows,'VariableNames',{'Dataset','Metric','ROI','TaskMinusRest_LMM_t','p_permutation','q_permutation','LMM_df'});
writetable(T,fullfile(out,'replication_roi_statistics.tsv'),'FileType','text','Delimiter','\t');

session_stats = write_hznu_session_tables(hznu_sessions,fullfile(out,'HZNU'));
if do_plot
    draw_figure2_replication(replication,panels);
    draw_hznu_session_tables(session_stats,fullfile(panels,'HZNU'));
end
end

function row = summary_row(R,segment,metric,a,q,lengths)
ci = -fliplr(a.ci(:)');
row = {R.config.name,segment,metric,-a.estimate,ci(1),ci(2),-a.t,a.p_perm,q, ...
    numel(R.subjects),min(lengths(:,1)),max(lengths(:,1)), ...
    min(lengths(:,2:end),[],'all'),max(lengths(:,2:end),[],'all'), ...
    R.config.nfft,R.delta_f,a.df};
end
