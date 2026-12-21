function S = resample_psd_statistics(S)
% Recompute inference from participant metrics, preserving PSD/PLE fits.
revision='linear_psd_reml_per_map_20261215';
if isfield(S.meta,'inference_revision') && strcmp(S.meta.inference_revision,revision), return; end
n=S.meta.nSubj; c=S.meta.nSes; r=S.meta.nROI;
bands=S.meta.target; nb=numel(bands);
names=S.meta.session_names; pairs=S.meta.pairs; np=size(pairs,1);
nPerm=S.meta.nPerm;
% Figure 2 structures historically store first minus second.
fields={'background_level','ple','absolute','expected_sf','deviation'};
for level={'brain','roi'}
    key=level{1}; subject=S.(key).subject;
    if strcmp(key,'brain'), nr=1; else, nr=r; end
    Y=zeros(nr*(2+3*nb),n,c);
    Y(1:nr,:,:)=reshape(subject.background_level,nr,n,c);
    Y(nr+(1:nr),:,:)=reshape(subject.ple,nr,n,c);
    for j=3:5
        data=reshape(subject.(fields{j}),nr,n,c,nb);
        rows=(2+(j-3)*nb)*nr+(1:nr*nb);
        Y(rows,:,:)=reshape(permute(data,[1 4 2 3]),nr*nb,n,c);
    end
    T=condition_spectral_tests(Y,names,fliplr(pairs),nPerm,1,false);
    % Reuse the unchanged original LMM estimates where available.
    if ~isfield(S.meta,'power_scale') && isfield(S.(key),'background_level') && ...
            ((strcmp(key,'brain') && isfield(S.(key).background_level.pair,'p_lmm')) || ...
             (strcmp(key,'roi') && isfield(S.(key).background_level,'t_lmm')))
        for j=1:5
            if j<=2, indices=1; else, indices=1:nb; end
            for b=indices
                if j<=2
                    rows=(j-1)*nr+(1:nr); old=S.(key).(fields{j});
                else
                    rows=(2+(j-3)*nb+b-1)*nr+(1:nr); old=S.(key).band(b).(fields{j});
                end
                if strcmp(key,'brain')
                    T.t(rows,:)=[old.pair.t]; T.se(rows,:)=[old.pair.se];
                    T.df(rows,:)=[old.pair.df]; T.estimate(rows,:)=[old.pair.estimate];
                else
                    T.t(rows,:)=old.t_lmm; T.se(rows,:)=old.se;
                    T.df(rows,:)=old.df; T.estimate(rows,:)=old.estimate;
                end
            end
        end
    else
        L=balanced_lmm_contrasts(Y,fliplr(pairs));
        % L uses second minus first; the historical Figure 2 direction is reversed.
        T.estimate=-L.estimate; T.t=-L.t; T.se=L.se; T.df=L.df;
    end
    for j=1:5
        if j<=2, indices=1; else, indices=1:nb; end
        for b=indices
            if j<=2, rows=(j-1)*nr+(1:nr);
            else, rows=(2+(j-3)*nb+b-1)*nr+(1:nr); end
            A=extract(T,rows,np,strcmp(key,'brain'),S.meta.pair_names);
            if j<=2
                S.(key).(fields{j})=A;
            else
                S.(key).band(b).label=bands(b).label;
                S.(key).band(b).range=bands(b).range;
                S.(key).band(b).(fields{j})=A;
            end
        end
    end
    % Whole-brain families are unchanged. Parcel tests use one family per map.
    for j=1:2
        A=S.(key).(fields{j});
        if strcmp(key,'brain')
            q = spm_P_FDR([A.pair.p_perm]);
            for p=1:np, A.pair(p).p_perm_fdr=q(p); end
        else
            A.p_perm_fdr = parcel_map_fdr(A.p_perm,nr);
        end
        S.(key).(fields{j})=A;
    end
    for j=3:5
        if strcmp(key,'brain'), p=zeros(nb,np); else, p=zeros(nr,nb,np); end
        for b=1:nb
            A=S.(key).band(b).(fields{j});
            if strcmp(key,'brain'), p(b,:)=[A.pair.p_perm];
            else, p(:,b,:)=reshape(A.p_perm,nr,1,np); end
        end
        if strcmp(key,'brain')
            q = spm_P_FDR(p);
        else
            q = parcel_map_fdr(p,nr);
        end
        for b=1:nb
            if strcmp(key,'brain')
                for ip=1:np, S.(key).band(b).(fields{j}).pair(ip).p_perm_fdr=q(b,ip); end
            else
                S.(key).band(b).(fields{j}).p_perm_fdr=reshape(q(:,b,:),nr,np);
            end
        end
    end
end
S=joint_ple_brain_fdr(S);
S.meta.primary_inference='Random-intercept REML LMM estimates/t; participant-bootstrap percentile CIs and paired-t sign-flip p; BH-FDR.';
S.meta.inference_revision=revision;
S.meta.parcel_fdr_family='BH within each metric, band and contrast across parcels';
S.meta.estimate_model='Value ~ Condition + (1|Subject), REML';
S.meta.nBootstrap=10000; S.meta.resampling_seed=1;
end

function A=extract(T,rows,np,isbrain,pair_names)
if isbrain
    for p=1:np
        a=struct('name',pair_names{p},'estimate',T.estimate(rows,p), ...
            'se',T.se(rows,p),'t',T.t(rows,p),'t_perm',T.t_perm(rows,p), ...
            'df',T.df(rows,p),'p_perm',T.p_perm(rows,p), ...
            'ci',reshape(T.ci(rows,p,:),1,2),'dz',T.dz(rows,p));
        A.pair(p)=a;
    end
else
    for field={'estimate','se','t_perm','df','p_perm','dz'}
        name=field{1}; A.(name)=T.(name)(rows,:);
    end
    A.ci=T.ci(rows,:,:);
    A.t_lmm=T.t(rows,:);
end
end
