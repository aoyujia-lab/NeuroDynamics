function [activation, coupling, residual_coupling] = figure4_uestc_beta_psd(R, task, method)
n = numel(R.subjects);
n_roi = R.config.data.nROI;
X = R.design(task).X{method};
coefficient_rows = {[1 2],[1 4]};
inverse = pinv(X);
beta = zeros(n_roi,n,2);
power = zeros(n_roi,n,4);
bins = round(R.freq(:)*R.config.psd.nfft/R.config.data.FS)+1;
if nargout > 2, residual_power = zeros(n_roi,n,4); end
for subject = 1:n
    file = fullfile(R.source_data,R.subjects{subject},sprintf('ses-%d',task+1),'roisignals.mat');
    scan = load(file,'roisignals_GSR');
    signal = double(scan.roisignals_GSR');
    coefficients = inverse*signal;
    beta(:,subject,:) = coefficients(coefficient_rows{method},:)';
    if nargout > 2
        residual = signal-X*coefficients;
        density = periodogram(residual-mean(residual,1),[],R.config.psd.nfft,R.config.data.FS);
        residual_power(:,subject,:) = band_psd(density(bins,:),R.meta.target);
    end
    if isfield(R.config.psd,'linear_detrend') && R.config.psd.linear_detrend
        signal = detrend(signal,1);
    end
    density = periodogram(signal,[],R.config.psd.nfft,R.config.data.FS);
    power(:,subject,:) = band_psd(density(bins,:),R.meta.target);
end

roi = (1:n_roi)';
activation_rows = cell(2,1);
for stream = 1:2
    Z = beta(:,:,stream);
    [~,p,ci,test] = ttest(Z,0,'Dim',2);
    q = mafdr(p,'BHFDR',true);
    activation_rows{stream} = table(repmat(stream,n_roi,1),roi,repmat(n,n_roi,1), ...
        mean(Z,2),ci(:,1),ci(:,2),test.tstat/sqrt(n),test.tstat,p,q,sum(~isnan(Z),2)-1, ...
        'VariableNames',{'Stream','ROI','N','MeanBeta','CI95_low','CI95_high','Cohen_d','t','p','q','df'});
end
activation = vertcat(activation_rows{:});
coupling = correlation_table(beta,power);
if nargout > 2, residual_coupling = correlation_table(beta,residual_power); end
end

function coupling = correlation_table(beta,power)
[n_roi,n,~] = size(beta);
roi = (1:n_roi)';
coupling_rows = cell(2,4);
for stream = 1:2
    Z = beta(:,:,stream);
    for b = 1:4
        S=correlation_resampling(Z,power(:,:,b),10000,1);
        result=[S.r S.ci S.p_perm];
        q = mafdr(result(:,4),'BHFDR',true);
        coupling_rows{stream,b} = table(repmat(stream,n_roi,1),repmat(b,n_roi,1),roi,repmat(n,n_roi,1), ...
            result(:,1),result(:,2),result(:,3),result(:,4),q, ...
            'VariableNames',{'Stream','Band','ROI','N','Pearson_r','CI95_low','CI95_high','p','q'});
    end
end
coupling = vertcat(coupling_rows{:});
end

function powers=band_psd(density,bands)
powers=zeros(size(density,2),1,numel(bands));
for b=1:numel(bands)
    powers(:,1,b)=mean(density(bands(b).mask,:),1)';
end
end
