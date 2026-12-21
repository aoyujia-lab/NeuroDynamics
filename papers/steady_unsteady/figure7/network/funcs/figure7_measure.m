function M = figure7_measure(bold, drive, C, F, SC, input_set)
% Calculate absolute PSD and coherence across Welch windows.

%% Absolute PSD and two target bands
Y = bold-mean(bold, 1);
[density, frequency] = periodogram(Y, [], F.nfft, C.data.FS);
keep = find(frequency >= F.frequency_limits(1) & frequency <= F.frequency_limits(2));
keep(end) = [];
M.freq = frequency(keep);
M.df = C.data.FS/F.nfft;
density = density(keep, :);
for band = 1:2
    [~, center] = min(abs(M.freq-F.target_frequencies(band)));
    bins = center-1:center+1;
    M.bands{band} = bins;
    M.power_roi(band, :) = sum(density(bins, :), 1)*M.df;
end
%% Input-network mean to each ROI
input = SC.input_ids{input_set};
source_sum = sum(Y(:, input), 2);
source = source_sum/numel(input);
window = hamming(F.welch_window);
coherence = mscohere(source, Y, window, F.welch_overlap, F.nfft, C.data.FS);
% Exclude each target parcel from its own input-network reference.
for roi = input(:)'
    leave_one_out = (source_sum-Y(:, roi))/(numel(input)-1);
    coherence(:, roi) = mscohere(leave_one_out, Y(:, roi), window, F.welch_overlap, F.nfft, C.data.FS);
end
coherence = coherence(keep, :);
M.class_coherence = [mean(coherence(:, input), 2, 'omitnan') ...
    mean(coherence(:, setdiff(1:360, input)), 2, 'omitnan')];
M.network_psd = zeros(numel(keep), numel(F.networks));
M.network_coherence = zeros(numel(keep), numel(F.networks));
M.stimulus_coherence = nan(2, numel(F.networks));
for network = 1:numel(F.networks)
    inside = SC.group == network;
    M.network_psd(:, network) = mean(density(:, inside), 2);
    M.network_coherence(:, network) = mean(coherence(:, inside), 2, 'omitnan');
end
%% Stimulus to ROI coherence
for stream = 1:2
    if var(drive(:, stream), 1) == 0
        continue;
    end
    c = mscohere(drive(:, stream), Y, window, F.welch_overlap, F.nfft, C.data.FS);
    c = c(keep, :);
    for network = 1:numel(F.networks)
        M.stimulus_coherence(stream, network) = mean(c(M.bands{stream}, SC.group == network), 'all', 'omitnan');
    end
end
M.variance = var(Y, 1, 1);
M.mean_bold = mean(bold, 1);
M.welch_segments = floor((size(Y, 1)-F.welch_window)/(F.welch_window-F.welch_overlap))+1;
M.welch_enbw = C.data.FS*sum(window.^2)/sum(window)^2;
end
