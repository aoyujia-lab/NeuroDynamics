function R = figure5_replication_result(config)
[psd,freq,S]=calculate_replication_psd(config);
subjects={S.name};
z=zscore(psd,0,1);
if isempty(config.peak_bounds)
    [~,peak]=min(abs(freq-config.peak_frequency));
    indices={peak-1:peak+1};
else
    indices={find(freq>=config.peak_bounds(1) & freq<=config.peak_bounds(2))};
end
if ~isempty(config.low_range)
    indices{2}=find(freq>=config.low_range(1) & freq<=config.low_range(2));
end
models=cell(size(indices));
bins=cell(size(indices));
for i=1:numel(indices)
    bins{i}=freq(indices{i});
    feature=squeeze(mean(z(indices{i},:,:,:),1));
    models{i}=loso_svm(feature);
end
R.models = models;
R.subjects = subjects;
R.bins = bins;
end
