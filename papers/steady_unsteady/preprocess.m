function preprocess(options)
% UESTC nuisance regression and parcel PSC, or PSC from existing residuals.
% Use preprocess_hznu("native") for HZNU dense CIFTI and preprocess_hznu("prepare") for physiology.
arguments
    options.Dataset (1,1) string {mustBeMember(options.Dataset,["UESTC","HZNU","ZJU","all"])} = "UESTC"
    options.BoldRoot (1,1) string = ""
    options.ResidualRoot (1,1) string = ""
    options.OutputRoot (1,1) string = ""
end
paper = fileparts(mfilename('fullpath'));
setup_paths();
addpath(fullfile(paper,'preprocessing'));
P = figure_setup();
if any(options.Dataset == ["HZNU","ZJU","all"])
    preprocess_replication(P,options.Dataset);
end
if ~any(options.Dataset == ["UESTC","all"]), return; end
bold_root = options.BoldRoot;
if bold_root == "", bold_root = P.data.confound; end
out_root = options.OutputRoot;
if out_root == "", out_root = P.data.roisignals; end
source_root = options.ResidualRoot;
if source_root == "", source_root = bold_root; end
subjects = dir(fullfile(source_root,'sub-*'));
subjects = subjects([subjects.isdir]);
assert(~isempty(subjects),'No UESTC subject directories found.');
ids = string({subjects.name});
B = dir(fullfile(bold_root,'sub-*'));
B = B([B.isdir]);
[found,order] = ismember(ids,string({B.name}));
assert(all(found),'A residual is missing its corresponding dense BOLD input.');
wb = project_location('STEADY_UNSTEADY_WB_COMMAND','wb_command');
W = glasser_parcel_weights(P.data.atlas,wb);
C = params_main();
audit = cell(0,9);
for i = 1:numel(subjects)
    sessions = dir(fullfile(source_root,subjects(i).name,'ses-*'));
    sessions = sessions([sessions.isdir]);
    for j = 1:numel(sessions)
        session = sessions(j).name;
        assert(~isempty(regexp(session,'^ses-[0-9]+$','once')),'Expected a numeric session identifier.');
        func = fullfile(bold_root,B(order(i)).name,session,'func');
        [scan,bold_file] = read_dense_scan(func,P.data.atlas,wb);
        volumes = 11:size(scan,2);
        baseline = W*mean(scan(:,volumes),2);
        if options.ResidualRoot == ""
            S = regress_scan(scan,W,func);
        else
            S = load(fullfile(source_root,subjects(i).name,session,'roisignals.mat'));
        end
        assert(size(S.roisignals_GSR,2)==numel(volumes) && ...
            isequal(size(S.roisignals_GSR),size(S.roisignals_noGSR)), ...
            'Residual and retained-volume lengths differ for %s %s.',ids(i),session);
        [S,errors] = scale_roi_psc(S,baseline,volumes,C.psd.nfft,C.data.FS,C.psd.freq_range);
        S.PSC.source_bold_file = bold_file;
        target = fullfile(out_root,ids(i),session);
        if ~isfolder(target), mkdir(target); end
        save(fullfile(target,'roisignals.mat'),'-struct','S');
        audit(end+1,:) = {ids(i),session,numel(volumes),min(baseline),max(baseline), ...
            errors(1,1),errors(2,1),max(errors(:,2)),max(errors(:,3))}; %#ok<AGROW>
    end
end
T = cell2table(audit,'VariableNames',{'Subject','Session','Volumes','MinBaseline','MaxBaseline', ...
    'GSR_ZPSDMaxError','NoGSR_ZPSDMaxError','MaxFractionalPSDMaxError','MaxRelativePSDScalingError'});
assert(~isempty(T),'No UESTC sessions processed.');
writetable(T,fullfile(out_root,'PSC_verification.tsv'),'FileType','text','Delimiter','\t');
end

function [scan,source] = read_dense_scan(func,atlas,wb)
files = dir(fullfile(func,'*_dilate.dtseries.nii'));
if isempty(files)
    files = dir(fullfile(func,'*space-fsLR_den-91k*_bold.dtseries.nii'));
    assert(numel(files)==1,'Expected one undilated standard-space BOLD CIFTI.');
    source = fullfile(files.folder,files.name);
    target = [tempname '.dtseries.nii'];
    cleanup = onCleanup(@() delete_if_present(target)); %#ok<NASGU>
    prefix = 'Q1-Q6_RelatedParcellation210.';
    suffix = '.midthickness_MSMAll_2_d41_WRN_DeDrift.32k_fs_LR.surf.gii';
    left = fullfile(atlas,'Glasser_Template',[prefix 'L' suffix]);
    right = fullfile(atlas,'Glasser_Template',[prefix 'R' suffix]);
    command = sprintf('"%s" -cifti-dilate "%s" COLUMN 18 18 "%s" -left-surface "%s" -right-surface "%s"', ...
        wb,source,target,left,right);
    status = system(command);
    assert(status==0 && isfile(target),'Connectome Workbench dilation failed.');
else
    assert(numel(files)==1,'Expected exactly one dilated dense BOLD scan.');
    target = fullfile(files.folder,files.name);
    source = target;
end
B = cifti_read(target,'wbcmd',wb);
scan = double(B.cdata(1:59412,:));
end

function S = regress_scan(scan,W,func)
files = dir(fullfile(func,'*confounds_timeseries.tsv'));
assert(numel(files)==1,'Expected one scan confounds TSV.');
T = readtable(fullfile(files.folder,files.name),'FileType','text','Delimiter','\t','TreatAsMissing','n/a');
assert(height(T)==size(scan,2),'Confound rows do not match the BOLD volumes.');
motion = {'trans_x','trans_y','trans_z','rot_x','rot_y','rot_z'};
blocks = {T.csf,T.white_matter,T.framewise_displacement,T{:,motion},T{:,strcat(motion,'_derivative1')}};
Y = scan(:,2:end)';
for k = 1:numel(blocks)
    X = [blocks{k}(2:end,:),ones(size(Y,1),1)];
    assert(all(isfinite(X),'all'),'Nonfinite nuisance regressor after the first volume.');
    Y = Y-X*(X\Y);
end
sd = std(Y,0,1);
bad = any(~isfinite(Y),1) | sd > 100*median(sd(isfinite(sd)));
Y(:,bad) = 0;
S.GS_noGSR = mean(Y,2);
S.roisignals_noGSR = W*Y(10:end,:)';
X = [S.GS_noGSR ones(size(Y,1),1)];
Y = Y-X*(X\Y);
S.roisignals_GSR = W*Y(10:end,:)';
end

function delete_if_present(file)
if isfile(file), delete(file); end
end
