function [S,errors] = scale_roi_psc(S,baseline,volumes,nfft,fs,frequency_range)
% Divide parcel residuals by parcel-mean native BOLD from the retained scan.
assert(all(isfinite(baseline) & baseline>0),'Non-positive or nonfinite ROI baseline.');
scale = 100./baseline;
errors = zeros(2,3);
for k = 1:2
    fields = {'roisignals_GSR','roisignals_noGSR'};
    field = fields{k};
    native = double(S.(field));
    assert(size(native,1)==numel(baseline) && size(native,2)==numel(volumes) && ...
        all(isfinite(native),'all'),'Invalid native ROI residuals.');
    S.(field) = native.*scale;
    [a,f] = periodogram(native',[],nfft,fs);
    b = periodogram(S.(field)',[],nfft,fs);
    keep = f>=frequency_range(1) & f<=frequency_range(2) & f<fs/2;
    a = a(keep,:); b = b(keep,:);
    valid = sum(a,1)>0;
    expected = a.*scale'.^2;
    errors(k,1) = max(abs(normalized_columns(a)-normalized_columns(b)),[],'all');
    if any(valid)
        errors(k,2) = max(abs(a(:,valid)./sum(a(:,valid),1)-b(:,valid)./sum(b(:,valid),1)),[],'all');
    end
    errors(k,3) = max(abs(b-expected),[],'all')/max(max(expected,[],'all'),eps);
end
if isfield(S,'GS_noGSR')
    S.GS_noGSR_original = S.GS_noGSR;
    S = rmfield(S,'GS_noGSR');
end
S.baseline_roi = baseline;
S.psc_scale = scale;
S.PSC = struct('original_volume_indices',volumes, ...
    'formula','100 * parcel residual / retained-volume native parcel mean', ...
    'signal_units','%BOLD','psd_units','(%BOLD)^2/Hz');
end

function z = normalized_columns(x)
scale = std(x,0,1);
scale(scale==0) = 1;
z = (x-mean(x,1))./scale;
end
