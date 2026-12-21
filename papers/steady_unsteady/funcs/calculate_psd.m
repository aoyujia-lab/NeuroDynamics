function [fraction,z,power,freq,subjects] = calculate_psd(P,C)
% UESTC arrays are frequency x parcel x participant x condition.
subjects=uestc_cohort(dir(fullfile(P.data.roisignals,'sub-*')),C);
sessions={'ses-1','ses-2','ses-3'}; % Rest, Steady, Unsteady
field='roisignals_GSR';
if ~C.data.GSR, field='roisignals_noGSR'; end
grid=(0:C.psd.nfft/2)'*C.data.FS/C.psd.nfft;
keep=grid>=C.psd.freq_range(1) & grid<C.psd.freq_range(2);
freq=grid(keep);
power=zeros(numel(freq),C.data.nROI,numel(subjects),3);
method=string(C.psd.method);
for i=1:numel(subjects)
    for j=1:3
        file=fullfile(P.data.roisignals,subjects(i).name,sessions{j},'roisignals.mat');
        scan=load(file,field);
        x=double(scan.(field)');
        confounds=[];
        if method=="Spike"
            confounds=spike_confounds('UESTC',subjects(i).name,sessions{j},size(x,1));
        elseif C.psd.linear_detrend
            x=detrend(x,1);
        end
        density=scan_psd(x,C.data.FS,C.psd.nfft,method,116,confounds);
        power(:,:,i,j)=density(keep,:);
    end
end
fraction=power./sum(power,1);
z=zscore(power,0,1);
end
