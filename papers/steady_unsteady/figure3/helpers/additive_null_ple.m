function P=additive_null_ple(R,figure2_file,out)
% Apply the Figure 2 whole-brain PLE definition to the two direct data sources.
A=load(figure2_file,'freq_out','stats_ple','C');
assert(isequal(A.freq_out(:),R.freq(:)) && A.C.data.GSR==R.config.data.GSR, ...
    'Figure 2 and additive null must use the same frequency grid and GSR setting.');
meta=A.stats_ple.meta;
x=log(R.freq(:))-log(meta.reference_frequency);
df=R.freq(2)-R.freq(1);
fit=meta.background_mask(:);
n=numel(R.subjects);
nCondition=numel(R.conditions);
P.metric_names={'Background level','Spectral exponent',R.band_names{:}};
P.measure_names=[{'Background level','Spectral exponent'},repmat({'Band deviation'},1,4)];
P.stems={'background','exponent','deviation_0p083','deviation_0p125','deviation_low','deviation_broad'};
P.meta=meta;
sources={'empirical','additive'};
target_order=zeros(1,4);
for band=1:4
    matches=arrayfun(@(target) isequal(find(target.mask),R.bands{band}(:)),meta.target);
    assert(nnz(matches)==1,'The Figure 2 and additive-null band masks differ.');
    target_order(band)=find(matches);
end
for source=1:2
    name=sources{source};
    power=R.(name).power;
    assert(all(isfinite(power(:)) & power(:)>0));
    [fitted,amplitude,exponent]=fit_linear_power_law(reshape(power,numel(x),[]),x,fit);
    fitted=reshape(fitted,size(power));
    P.(name).fitted=fitted;
    P.(name).deviation=power-fitted;
    values=zeros(n,nCondition,6);
    values(:,:,1)=reshape(amplitude,n,nCondition);
    values(:,:,2)=reshape(exponent,n,nCondition);
    for band=1:4
        bins=R.bands{band};
        values(:,:,band+2)=squeeze(sum(P.(name).deviation(bins,:,:),1))*df;
    end
    P.(name).values=values;
end
expected=cat(3,A.stats_ple.brain.subject.background_level,A.stats_ple.brain.subject.ple, ...
    A.stats_ple.brain.subject.deviation(:,:,target_order));
assert(max(abs(P.empirical.values(:)-expected(:)))<1e-10, ...
    'Empirical fitted metrics must match Figure 2.');

pairs=[1 2; 2 3; 1 3];
rows=cell(0,14);
for source=1:2
    name=sources{source};
    for metric=1:6
        for pair=1:size(pairs,1)
            reference=pairs(pair,1); condition=pairs(pair,2);
            d=P.(name).values(:,condition,metric)-P.(name).values(:,reference,metric);
            A=paired_resampling(d',R.settings.n_permutations,1);
            ci=A.ci; p=A.p_perm;
            rows(end+1,:)={name,R.conditions{reference},R.conditions{condition}, ...
                P.measure_names{metric},P.metric_names{metric},n,mean(d),ci(1),ci(2), ...
                A.t,n-1,p,nnz(d>0),nnz(d<0)};
        end
    end
end
T=cell2table(rows,'VariableNames',{'Source','Reference','Condition','Measure','Target','N', ...
    'Estimate','CI_low','CI_high','Paired_t','DF','p_signflip','N_positive','N_negative'});
T.q_joint = spm_P_FDR(T.p_signflip);
P.stats=T;
if ~isfolder(out), mkdir(out); end
writetable(T,fullfile(out,'ple_statistics.tsv'),'FileType','text','Delimiter','\t');
save(fullfile(out,'ple_results.mat'),'P','-v7.3');
end
