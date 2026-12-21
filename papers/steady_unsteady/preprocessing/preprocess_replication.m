function preprocess_replication(P,dataset)
out = project_location('STEADY_UNSTEADY_REPLICATION_PSC_ROOT', ...
    fullfile(P.results.input_revision,'figure2_raw_and_ple','replication_roi_psc'));
if ~isfolder(out), mkdir(out); end
atlas_root = P.data.atlas;
song_root = project_location('STEADY_UNSTEADY_ZJU_RAW',fullfile(P.data.root,'ZJU'));
zirui_root = project_location('STEADY_UNSTEADY_HZNU_RAW',fullfile(P.data.root,'HZNU'));
wb = project_location('STEADY_UNSTEADY_WB_COMMAND','wb_command');
audit = cell(0,9);
audit_file = fullfile(out,'replication_PSC_verification.tsv');
if isfile(audit_file)
    audit = table2cell(readtable(audit_file,'FileType','text','Delimiter','\t'));
end

if any(dataset == ["HZNU","all"])
%% HZNU: Glasser ROI means for Rest and all six task runs
H = params_hznu();
H.sessions = arrayfun(@(run) sprintf('ses-%d',run),1:7,'UniformOutput',false);
W = glasser_parcel_weights(atlas_root,wb);
subjects = dir(fullfile(H.data_dir, 'sub-*'));
for i = 1:numel(subjects)
    subject = subjects(i).name;
    public_id = public_subject_ids(subject);
    raw_subject = find_raw_subject(fullfile(zirui_root,'BIDS_derivative'),public_id);
    for j = 1:numel(H.sessions)
        session = H.sessions{j};
        destination = fullfile(out,H.name,subject,session);
        existing = psc_row(audit,H.name,public_id,session);
        if any(existing) && isfile(fullfile(destination,'roisignals.mat')), continue; end
        audit(existing,:) = [];
        source = fullfile(H.data_dir, subject, session, 'roisignals.mat');
        S = load(source);
        func = fullfile(zirui_root, 'BIDS_derivative', raw_subject, session, 'func');
        files = dir(fullfile(func, '*_dilate.dtseries.nii'));
        bold = fullfile(files(1).folder, files(1).name);
        B = cifti_read(bold, 'wbcmd', wb);
        n = size(B.cdata,2);
        volumes = 11:n;
        if numel(volumes) ~= size(S.roisignals_GSR,2)
            error('HZNU retained-volume mismatch for %s %s.', subject, session);
        end
        % Work on short blocks to avoid a double copy of the entire dense task scan.
        raw_roi = zeros(360,n);
        for k = 1:100:n
            block = k:min(k+99,n);
            raw_roi(:,block) = W*double(B.cdata(1:59412,block));
        end
        clear B;
        baseline = mean(raw_roi(:,volumes),2);
        match_error = hznu_residual_error(raw_roi, S, func);
        if match_error > 1e-6
            error('HZNU ROI correspondence failed for %s %s (error %.4g).', subject, session, match_error);
        end
        audit(end+1,:) = save_psc(S,baseline,volumes,H,public_id,session,destination,match_error);
    end
    fprintf('HZNU PSC %d/%d\n',i,numel(subjects));
end

end

if any(dataset == ["ZJU","all"])
%% ZJU: Brainnetome ROI means from the normalized scans before covariate regression
Z = params_zju();
mask = spm_vol(fullfile(atlas_root, 'BN_Atlas_freesurfer', 'BN_Atlas_246_3mm.nii'));
labels = spm_read_vols(mask);
voxels = find(labels >= 1 & labels <= Z.nROI);
W = sparse(labels(voxels),voxels,1,Z.nROI,numel(labels));
W = W./sum(W,2);
conditions = {'REST','TASK'};
subjects = dir(fullfile(Z.data_dir, 'sub-*'));
for j = 1:numel(conditions)
    condition = conditions{j};
    session = Z.sessions{j};
    residuals = dir(fullfile(song_root,[condition '_DATA'],'*'));
    residuals = residuals([residuals.isdir] & ~ismember({residuals.name},{'.','..'}));
    for i = 1:numel(subjects)
        subject = subjects(i).name;
        public_id = public_subject_ids(subject);
        destination = fullfile(out,Z.name,subject,session);
        existing = psc_row(audit,Z.name,public_id,session);
        if any(existing) && isfile(fullfile(destination,'roisignals.mat')), continue; end
        audit(existing,:) = [];
        source = fullfile(Z.data_dir,subject,session,'roisignals.mat');
        S = load(source);
        scan_id = residuals(i).name;
        residual_file = fullfile(residuals(i).folder,scan_id,'CovRegressed_4DVolume.nii');
        residual = spm_vol(residual_file);
        % Check the numbered ROI file against the original subject-labelled residual volume.
        check = [1, floor(numel(residual)/2), numel(residual)];
        parcel_residual = W*reshape(spm_read_vols(residual(check)),[],numel(check));
        match_error = max(abs(parcel_residual-S.roisignals_noGSR(:,check)),[],'all');
        if match_error > 1e-6
            error('ZJU ROI correspondence failed for %s %s (error %.4g).',public_id,session,match_error);
        end
        folder1 = [condition '1'];
        folder2 = [condition '2'];
        files = [dir(fullfile(song_root,folder1,[folder1 '_FunRawARW'],scan_id,'*.nii')); ...
                 dir(fullfile(song_root,folder2,[folder2 '_FunRawARW'],scan_id,'*.nii'))];
        if numel(files) ~= 1
            error('Expected one ZJU baseline file for %s %s; found %d.',public_id,session,numel(files));
        end
        bold = fullfile(files(1).folder,files(1).name);
        raw = spm_vol(bold);
        volumes = 1:numel(raw);
        if numel(raw) ~= size(S.roisignals_GSR,2) || ...
                ~isequal(raw(1).dim, mask.dim) || max(abs(raw(1).mat-mask.mat),[],'all') > 1e-5
            error('ZJU original volume count or grid differs for %s %s.',public_id,session);
        end
        baseline = W*mean(reshape(spm_read_vols(raw),[],numel(raw)),2);
        audit(end+1,:) = save_psc(S,baseline,volumes,Z,public_id,session,destination,match_error);
        fprintf('ZJU PSC %s %d/%d\n',session,i,numel(subjects));
    end
end

end

%% Export the PSC conversion and PSD equivalence audit
T = cell2table(audit,'VariableNames',{'Dataset','Subject','Session','Volumes','MinBaseline','MaxBaseline','SourceResidualMaxError','GSR_ZPSDMaxError','NoGSR_ZPSDMaxError'});
writetable(T,audit_file,'FileType','text','Delimiter','\t');
fprintf('Verified %d PSC scans. Maximum Z-PSD change %.4g.\n',height(T), ...
    max([T.GSR_ZPSDMaxError; T.NoGSR_ZPSDMaxError]));
end

function rows = psc_row(audit,dataset,subject,session)
rows = false(size(audit,1),1);
if ~isempty(audit)
    rows = strcmp(audit(:,1),dataset) & strcmp(audit(:,2),subject) & strcmp(audit(:,3),session);
end
end

function mismatch = hznu_residual_error(raw_roi,S,func)
% Verify the existing ROI residuals using the fixed nuisance regressors.
file = dir(fullfile(func,'*confounds_timeseries.tsv'));
T = readtable(fullfile(file(1).folder,file(1).name),'FileType','text','Delimiter','\t');
motion = {'trans_x','trans_y','trans_z','rot_x','rot_y','rot_z'};
confounds = {T.csf,T.white_matter,T.framewise_displacement, ...
    T{:,motion},T{:,strcat(motion,'_derivative1')},[NaN; S.GS_noGSR(:)]};
Y = raw_roi(:,2:end)';
for k = 1:numel(confounds)
    X = [confounds{k}(2:end,:),ones(size(Y,1),1)];
    Y = Y-X*(X\Y);
end
mismatch = max(abs(Y(10:end,:)'-S.roisignals_GSR),[],'all');
end

function row = save_psc(S,baseline,volumes,C,subject,session,destination,match_error)
S = struct('roisignals_GSR',S.roisignals_GSR,'roisignals_noGSR',S.roisignals_noGSR);
[S,errors] = scale_roi_psc(S,baseline,volumes,C.nfft,1/C.TR,C.fit_range);
S.PSC.source_residual_max_error = match_error;
if ~isfolder(destination), mkdir(destination); end
save(fullfile(destination,'roisignals.mat'),'-struct','S');
row = {C.name,subject,session,numel(volumes),min(baseline),max(baseline), ...
    match_error,errors(1,1),errors(2,1)};
end

function name = find_raw_subject(folder,id)
subjects = dir(fullfile(folder,'sub-*'));
subjects = subjects([subjects.isdir]);
match = public_subject_ids({subjects.name}) == id;
assert(nnz(match)==1,'Missing or ambiguous dense scan ID %s.',id);
name = subjects(match).name;
end
