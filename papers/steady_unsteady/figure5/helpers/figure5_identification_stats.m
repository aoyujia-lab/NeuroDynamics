function figure5_identification_stats(I,z,out,checkpoints,options)
% Reassign identity labels independently by run and use the same assignment
% in every pair and for both modalities and all frequency bins.
patterns=cat(1,permute(I.psd_band,[4 1 2 3]),permute(I.beta,[4 1 2 3]),z);
[nMetrics,~,n,nRuns]=size(patterns);
available=reshape(all(all(isfinite(patterns),1),2),n,nRuns);
assert(nnz(any(~available,1))<=1,'This permutation design allows one run with incomplete coverage.');
variants=cell(nRuns,nRuns);
for ref=1:nRuns
    for query=setdiff(1:nRuns,ref)
        ref_ids=find(available(:,ref));
        query_ids=find(available(:,query));
        a=standardize_patterns(patterns(:,:,ref_ids,ref));
        b=standardize_patterns(patterns(:,:,query_ids,query));
        sim=pagemtimes(b,'none',a,'transpose');
        [~,top]=maxk(sim,1+nnz(~available(:,query)),2);
        winner=permute(reshape(ref_ids(top),size(top)),[3 1 2]);
        variants{ref,query}=struct('winners',winner, ...
            'query_ids',query_ids,'missing_query',find(~available(:,query)), ...
            'n',nnz(available(:,ref)&available(:,query)));
    end
end
identity=repmat((1:n)',1,1,nRuns);
[observed,counts]=evaluate(variants,identity,nMetrics,n,nRuns);
assert(max(abs(observed(1:2)-I.mean_accuracy(:)))<1e-12);
assert(max(abs(observed(3:end)-I.frequency_accuracy(:)))<1e-12);

seed=4200;
nPerm=options.Permutations;
batch_size=128;
folder=fullfile(checkpoints,sprintf('permutations_%d',nPerm));
key=struct('revision',2,'seed',seed,'variants',{variants});
figure5_checkpoint(fullfile(folder,'inputs.mat'),key,@() true);
null=nan(nMetrics,nPerm);
for first=1:batch_size:nPerm
    ids=first:min(first+batch_size-1,nPerm);
    file=fullfile(folder,sprintf('%05d_to_%05d.mat',ids(1),ids(end)));
    null(:,ids)=figure5_checkpoint(file,ids,@() null_batch(variants,ids,seed,nMetrics,n,nRuns));
    if mod(first-1,10*batch_size)==0 || ids(end)==nPerm
        fprintf('Identification: %d/%d permutations\n',ids(end),nPerm);
    end
end

p=(1+sum(null>=observed,2))/(nPerm+1);
max_f=max(null(3:end,:),[],1);
p_fwer=(1+sum(max_f>=observed(3:end),2))/(nPerm+1);
chance=mean(1./counts);
T=table(["PSD";"GLM"],observed(1:2),repmat(chance,2,1),p(1:2), ...
    mafdr(p(1:2),'BHFDR',true),repmat(nPerm,2,1), ...
    'VariableNames',{'Feature','Accuracy','Chance','p_identity_permutation','q_BH','Permutations'});
write(T,out,'C_identification_inference');
T=table(I.freq,observed(3:end),repmat(chance,nMetrics-2,1),p(3:end),p_fwer, ...
    'VariableNames',{'Frequency_Hz','Accuracy','Chance','p_identity_permutation','p_frequency_FWER'});
write(T,out,'C_identification_frequency_inference');
writelines(["The test statistic is the mean accuracy across 30 ordered run pairs. " + ...
    sprintf('Run pairs use %d to %d eligible participants.',min(counts),max(counts)); ...
    "For each permutation, independently shuffle assigned identities within each run. " + ...
    "Reuse that run's assignment in all pairs, for PSD and GLM and for all frequency bins."; ...
    "Each comparison uses the same complete six-run cohort. " + ...
    "The mean reciprocal pool size is the nominal chance accuracy."; ...
    "The maximum single-bin accuracy across frequencies controls family-wise error. " + ...
    "Benjamini–Hochberg adjusts the two task-band chance tests."; ...
    "For Figure 5C use C_identification_estimates and C_identification_signflip (seeds 20261113 and 2)."], ...
    fullfile(out,'C_identification_methods.txt'));
end

function Y=standardize_patterns(X)
% Correlations across ROIs for all metrics, in one paged multiplication.
Y=permute(X,[3 2 1]);
Y=Y-mean(Y,2);
Y=Y./sqrt(sum(Y.^2,2));
assert(all(isfinite(Y),'all'));
end

function results=null_batch(variants,ids,seed,nMetrics,n,nRuns)
labels=zeros(n,numel(ids),nRuns);
for i=1:numel(ids)
    stream=RandStream('mt19937ar','Seed',seed+ids(i));
    [~,labels(:,i,:)]=sort(rand(stream,n,1,nRuns),1);
end
results=evaluate(variants,labels,nMetrics,n,nRuns);
end

function [total,counts]=evaluate(variants,labels,nMetrics,n,nRuns)
nDraw=size(labels,2);
offset=n*(0:nDraw-1);
inverse=zeros(size(labels));
for run=1:nRuns
    inverse(labels(:,:,run)+offset+(run-1)*n*nDraw)=repmat((1:n)',1,nDraw);
end
total=zeros(nMetrics,nDraw);
counts=zeros(1,nRuns*(nRuns-1));
pair=0;
for ref=1:nRuns
    inv=inverse(:,:,ref);
    for query=setdiff(1:nRuns,ref)
        pair=pair+1;
        M=variants{ref,query};
        q=labels(M.query_ids,:,query);
        target=reshape(inv(q+offset),1,numel(M.query_ids),nDraw);
        winner=M.winners(:,:,1);
        if ~isempty(M.missing_query)
            dropped=inv(labels(M.missing_query,:,query)+offset);
            % Advance past every gallery identity absent from the query run.
            for rank=2:size(M.winners,3)
                substitute=false(nMetrics,numel(M.query_ids),nDraw);
                for k=1:size(dropped,1)
                    substitute=substitute | winner==reshape(dropped(k,:),1,1,nDraw);
                end
                winner=winner.*~substitute+M.winners(:,:,rank).*substitute;
            end
        end
        hit=winner==target;
        total=total+reshape(sum(hit,2)/M.n,nMetrics,nDraw);
        counts(pair)=M.n;
    end
end
total=total/pair;
end

function write(T,out,stem)
writetable(T,fullfile(out,[stem '.tsv']),'FileType','text','Delimiter','\t');
end
