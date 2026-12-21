function [I,z] = analyse_figure5_identification(F)
% HZNU: full-length PSC and canonical GLM maps aligned to the E-Prime ready event.
H=F.hznu; subjects=dir(fullfile(H.data_dir,'sub*')); subjects=subjects([subjects.isdir]);
I.subjects={subjects.name}; n=numel(subjects); nRun=numel(H.sessions);
I.settings=H; I.run_names=H.sessions;
G=load(H.glm_file,'R','subjects');
[found,subject_order]=ismember(I.subjects,G.subjects);
assert(all(found) && numel(G.R)==nRun);
f=(0:H.nfft/2)'/(H.TR*H.nfft);
keep=find(f>=H.fingerprint_normalization(1) & f<=H.fingerprint_normalization(2));
I.freq=f(keep);
I.peak_index=find(I.freq>=H.peak_bounds(1) & I.freq<H.peak_bounds(2));
z=zeros(numel(keep),H.nROI,n,nRun);
I.beta=nan(H.nROI,n,nRun); I.has_events=false(n,nRun);
I.scan_lengths=zeros(n,nRun); I.event_count=zeros(n,nRun);
for run=1:nRun
    I.beta(:,:,run)=G.R(run).beta(:,subject_order,1);
    I.event_count(:,run)=cellfun(@numel,G.R(run).onsets_seconds(subject_order));
    I.has_events(:,run)=I.event_count(:,run)>0 & all(isfinite(I.beta(:,:,run)),1)';
end
for subject=1:n
    for run=1:nRun
        file=fullfile(H.data_dir,subjects(subject).name,H.sessions{run},'roisignals.mat');
        data=load(file,H.signal_field,'PSC');
        assert(isfield(data,'PSC') && strcmp(data.PSC.signal_units,'%BOLD'),'Expected PSC ROI data: %s',file);
        Y=double(data.(H.signal_field)'); I.scan_lengths(subject,run)=size(Y,1);
        assert(size(Y,1)<=H.nfft,'NFFT must be at least the scan length: %s',file);
        if H.linear_detrend, Y=detrend(Y,1); end
        power=periodogram(Y,[],H.nfft,1/H.TR);
        z(:,:,subject,run)=zscore(power(keep,:),0,1);
    end
    fprintf('HZNU identification: %d/%d\n',subject,n);
end
I.psd_band=squeeze(mean(z(I.peak_index,:,:,:),1));
psd_matched=I.psd_band;
eligible=hznu_run_eligibility(H,I.subjects,H.sessions);
for run=1:nRun
    full_length=mode(I.scan_lengths(:,run));
    valid=(I.scan_lengths(:,run)==full_length)' & I.has_events(:,run)' & ...
        eligible(:,run)' & all(isfinite(I.psd_band(:,:,run)),1);
    psd_matched(:,~valid,run)=NaN;
    I.beta(:,~valid,run)=NaN;
    z(:,:,~valid,run)=NaN;
end
I.psd_band=psd_matched;
[I.frequency_accuracy,I.frequency_runpair_accuracy]=fingerprinting(z);
I.psd=match_runs(psd_matched); I.glm=match_runs(I.beta);
assert(isequaln(I.psd.n,I.glm.n));
I.frequency_chance=mean(I.psd.chance,'all','omitnan');
I.mean_accuracy=[mean(I.psd.accuracy,'all','omitnan') mean(I.glm.accuracy,'all','omitnan')];
I.note=['Single-bin PSD, band-averaged PSD and GLM use the same eligible identities. ', ...
    'The GLM uses Figure 4 canonical task betas with scanner-aligned event timing.'];
end

function M = match_runs(patterns)
[~,n,nRun]=size(patterns); M.accuracy=nan(nRun); M.n=nan(nRun);
M.correct=nan(n,nRun,nRun); M.similarity=nan(n,n,nRun,nRun);
for reference=1:nRun
    for query=1:nRun
        if reference==query, continue; end
        valid=all(isfinite(patterns(:,:,reference)),1) & all(isfinite(patterns(:,:,query)),1);
        indices=find(valid);
        similarity=corr(patterns(:,valid,query),patterns(:,valid,reference));
        [~,prediction]=max(similarity,[],2); correct=prediction==(1:numel(indices))';
        M.correct(indices,reference,query)=correct;
        M.similarity(indices,indices,reference,query)=similarity;
        M.accuracy(reference,query)=mean(correct); M.n(reference,query)=numel(indices);
    end
end
M.mean_similarity=mean(M.similarity,[3 4],'omitnan');
M.chance=1./M.n;
end
