function figure2_main(options)
% Figure 2. UESTC spectra, paired whole-brain estimates and parcel maps.
arguments
    options.Method (1,1) string {mustBeMember(options.Method,["periodogram","Welch","Spike"])} = "periodogram"
    options.GSR (1,1) logical = true
    options.Recalculate (1,1) logical = false
    options.Plot (1,1) logical = true
end
%% Setup
paper = fileparts(fileparts(mfilename('fullpath')));
addpath(paper);
setup_paths();

[P,C] = figure_setup(options.GSR);
C.psd.method=options.Method;
sensitivity=options.Method~="periodogram";
if sensitivity
    assert(options.GSR,'Welch and spike analyses use GSR.');
    P.results.revision=[P.results.revision '_' char(options.Method)];
end
out = fullfile(P.results.revision, 'figure2_raw_and_ple');
if ~isfolder(out), mkdir(out); end
% Keep the legacy cache name because Figure 4 reads it.
result_file = fullfile(out, 'figure1_uestc_raw_and_ple_results.mat');
panels = fullfile(P.results.panels,'Figure2','Main','UESTC');
if ~C.data.GSR
    panels = fullfile(P.results.panels,'Figure2','Supplement','noGSR_UESTC');
end
if sensitivity
    panels=fullfile(P.results.panels,'Figure2','Supplement',options.Method+"_UESTC");
end
%% Analysis
% A missing cache is built automatically.
if isfile(result_file) && ~options.Recalculate
    cached = load(result_file, 'stats_ple', 'freq_out', 'brain_psd', 'C');
    check_spectral_settings(cached.C,C,result_file);
end
if ~exist('cached','var') || ~isfield(cached.stats_ple.meta,'power_scale')
    [~, ~, power, freq_out] = calculate_psd(P, C);
    brain_psd = squeeze(mean(power, 2));
    psd_range = mean_psd_by_range(power, num2cell(1:numel(freq_out)));
    frequencies = num2cell(freq_out(:));
    [psd_range.freq] = frequencies{:};
    stats_ple = psd_ple_peak_stats(psd_range, ...
        'SessionNames', {'Rest', 'Steady', 'Unsteady'}, 'NPerm', C.stats.n_perm, 'Seed', 1, ...
        'FitRange', C.ple.fit_range, 'LowRange', C.ple.low_range, 'HighRange', C.ple.high_range, ...
        'FitExcludeRange', C.ple.fit_exclude_range, 'LowLabel', C.ple.low_label);
    save(result_file, 'stats_ple', 'freq_out', 'brain_psd', 'C', '-v7.3');
else
    stats_ple = resample_psd_statistics(cached.stats_ple);
    if ~isequaln(stats_ple.meta, cached.stats_ple.meta)
        save(result_file,'stats_ple','-append');
    end
    freq_out = cached.freq_out;
    brain_psd = cached.brain_psd;
end

% Whole-brain statistics and subject values
write_figure2_wholebrain_statistics(stats_ple,out);
power = stats_ple.brain.subject.absolute;
bandwidth = arrayfun(@(b) nnz(b.mask)*(freq_out(2)-freq_out(1)), stats_ple.meta.target);
density = power./reshape(bandwidth,1,1,[]);
[subject, condition, band] = ndgrid(1:size(power,1), 1:3, 1:4);
condition_names = {'Rest', 'Steady', 'Unsteady'};
band_names = {stats_ple.brain.band.label};
raw_values = table(subject(:), reshape(condition_names(condition(:)), [], 1), ...
    reshape(band_names(band(:)), [], 1), density(:), log(density(:)), power(:), ...
    'VariableNames', {'SubjectIndex', 'Condition', 'Band', ...
                      'MeanRawPSDDensity', 'LogMeanRawPSDDensity', 'IntegratedBandPower'});
writetable(raw_values, fullfile(out, 'raw_subject_values.tsv'), ...
    'FileType','text','Delimiter','\t');

stats_out = fullfile(out,'statistics');
if ~isfolder(stats_out), mkdir(stats_out); end
write_figure2_roi_all_statistics(stats_ple,stats_out);

%% Visualization
[~,group] = fileparts(panels);
section = 'Main';
if sensitivity || ~C.data.GSR, section = 'Supplement'; end
tables = fullfile(P.results.figure_data,'Figure2',section,group);
copy_figure_tables(out,tables,["primary_wholebrain_statistics.tsv","raw_subject_values.tsv"]);
copy_figure_tables(stats_out,tables,"primary_ROI_statistics.tsv");
if options.Plot
    figure2_uestc_maps(stats_ple,freq_out,brain_psd,C,panels,'Steady_minus_Rest');
end
end
