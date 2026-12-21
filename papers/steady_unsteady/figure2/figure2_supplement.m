function figure2_supplement(options)
% S1–7 by default. Select Method="Welch" for S8–9 or "Spike" for S10–11.
% Section="coherence" computes the three-dataset S2 tables.
arguments
    options.Section (1,1) string {mustBeMember(options.Section,["standard","coherence"])} = "standard"
    options.Method (1,1) string {mustBeMember(options.Method,["periodogram","Welch","Spike"])} = "periodogram"
    options.Recalculate (1,1) logical = false
    options.Plot (1,1) logical = true
    options.ConfoundRoot (1,1) string = ""
end
%% Setup
paper = fileparts(fileparts(mfilename('fullpath')));
addpath(paper);
setup_paths();
HZ = preprocess_hznu();
if options.Section == "coherence"
    figureS2_coherence(HZ.data,HZ.out);
    figureS2_hznu_runs(HZ.data,HZ.out);
    return
end
if options.Method ~= "periodogram"
    if options.Method=="Spike"
        hznu_controls(HZ,options.Plot);
    end
    figure2_sensitivity(options.Method,HZ,Recalculate=options.Recalculate,Plot=options.Plot);
    figure2_hznu_source(HZ.out,fullfile(HZ.out,'source_tables'),options.Method);
    return
end
[P,C] = figure_setup(1);
[P_noGSR,C_noGSR] = figure_setup(0);
out = fullfile(P.results.panels,'Figure2','Supplement');

%% Analysis
recalculate = options.Recalculate;
fd_confound_root = char(options.ConfoundRoot);
cache = fullfile('figure2_raw_and_ple','figure1_uestc_raw_and_ple_results.mat');
for gsr = [true false]
    figure2_main(GSR=gsr,Recalculate=recalculate,Plot=false);
end
A = load(fullfile(P.results.revision,cache),'stats_ple','freq_out','brain_psd','C');
B = load(fullfile(P_noGSR.results.revision,cache),'stats_ple','freq_out','brain_psd','C');
check_spectral_settings(A.C,C,'UESTC GSR cache');
check_spectral_settings(B.C,C_noGSR,'UESTC noGSR cache');

%% Visualization and associated tables
contrasts = fullfile(out,'UESTC_contrasts');
tables = fullfile(P.results.figure_data,'Figure2','Supplement');
contrast_tables = fullfile(tables,'UESTC_contrasts');
if ~isfolder(contrast_tables), mkdir(contrast_tables); end
if options.Plot
    figure2_uestc_maps(A.stats_ple,A.freq_out,A.brain_psd,C,contrasts,'Steady_minus_Unsteady');
    figure2_uestc_maps(A.stats_ple,A.freq_out,A.brain_psd,C,contrasts,'Unsteady_minus_Rest');
    figure2_uestc_maps(B.stats_ple,B.freq_out,B.brain_psd,C_noGSR, ...
        fullfile(out,'noGSR_UESTC'),'Steady_minus_Rest');
end
write_figure2_roi_contrasts(A.stats_ple,contrast_tables);

figure2_replication(P,C,fullfile(out,'GSR_Replication'),recalculate,options.Plot,HZ);
figure2_frequency_clusters(P,C,fullfile(out,'GSR_Frequency_clusters'),recalculate,options.Plot);
figure2_replication(P_noGSR,C_noGSR,fullfile(out,'noGSR_Replication'),recalculate,options.Plot,HZ);
figure2_frequency_clusters(P_noGSR,C_noGSR,fullfile(out,'noGSR_Frequency_clusters'),recalculate,options.Plot);

hznu_controls(HZ,options.Plot);
figure2_hznu_source(HZ.out,fullfile(HZ.out,'source_tables'),["GSR","noGSR"]);
fd = uestc_mean_fd(P,C,recalculate,fd_confound_root);
if options.Plot
    draw_figure2_mean_fd(fd.freq,fd.power,fd.band_power,fd.conditions,fd.config,fd.stats, ...
        fd.band_names,fd.band_stems,fd.pairs,fullfile(out,'Mean_FD'));
end
figure2_coherence(P,C,fullfile(out,'Coherence'),recalculate,options.Plot);
for branch = ["GSR","noGSR"]
    if branch == "GSR", revision = P.results.revision; else, revision = P_noGSR.results.revision; end
    frequency = fullfile(revision,'figure2_raw_and_ple','frequency_supplement');
    replication = fullfile(tables,branch+"_Replication");
    copy_figure_tables(frequency,replication,"replication_*.tsv");
    copy_figure_tables(fullfile(frequency,'HZNU'),fullfile(replication,'HZNU'),"HZNU_task_sessions_statistics.tsv");
    clusters = fullfile(tables,branch+"_Frequency_clusters");
    copy_figure_tables(frequency,clusters,["all_frequency_*.tsv","significant_frequency_clusters.tsv","HZNU_joint_frequency_*.tsv"]);
    copy_figure_tables(fullfile(frequency,'HZNU','Runs'),fullfile(clusters,'HZNU','Runs'),"HZNU_run_frequency_*.tsv");
end
copy_figure_tables(fullfile(P.results.input_revision,'mean_FD_supplement'), ...
    fullfile(tables,'Mean_FD'),"FD_*.tsv");
copy_figure_tables(fullfile(P.results.revision,'coherence_raw_parcel_supplement'), ...
    fullfile(tables,'Coherence'),"*.tsv");
end
