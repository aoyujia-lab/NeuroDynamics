function R = prepare_figure5_features(P,C,F)
% Original ROI-wise spectral z scores; the same retained grid as Figure 2.
[~,z,~,R.freq,subjects]=calculate_psd(P,C);
R.subjects={subjects.name}; R.config=C; R.settings=F;
R.source_data=P.data.roisignals;
[~,p083]=min(abs(R.freq-1/12)); [~,p125]=min(abs(R.freq-1/8));
R.ranges={p083-1:p083+1,p125-1:p125+1, ...
    find(R.freq>=C.ple.low_range(1) & R.freq<=C.ple.low_range(2)), ...
    find(R.freq>=C.ple.high_range(1) & R.freq<=C.ple.high_range(2))};
R.psd=mean_psd_by_range(z,R.ranges,F.band_keys);

%% Match behavior and GLM features to the PSD subject order
RT=calc_rt(P,C);
files=dir(fullfile(P.data.behav,'*_steady*')); files=uestc_cohort(files,C);
ids=cellfun(@(x) str2double(regexp(x,'\d+','match','once')),R.subjects);
behavior_ids=arrayfun(@(x) str2double(regexp(x.name,'\d+','match','once')),files);
[matched,order]=ismember(ids,behavior_ids);
assert(all(matched) && numel(unique(behavior_ids))==numel(behavior_ids), ...
    'Expected one behavior record for every PSD participant.');
R.rt=[RT.steady.all.mean(order) RT.unsteady.all.mean(order)];
R.behavior_files={files(order).name};
glm_file=F.glm_file;
if exist(glm_file,'file')
    load(glm_file,'G');
else
    G.subjects=R.subjects; G.config=C; G.source_data=P.data.roisignals;
    design=build_hrf_comparison_designs(P,C);
    G.design=design;
    for task=1:2
        X=design(task).X{1};
        for subject=1:numel(R.subjects)
            S=load(fullfile(P.data.roisignals,subjects(subject).name,sprintf('ses-%d',task+1),'roisignals.mat'));
            if C.data.GSR, Y=double(S.roisignals_GSR');
            else, Y=double(S.roisignals_noGSR'); end
            beta=pinv(X)*Y;
            G.beta(:,subject,:,task)=beta(1:2,:)';
        end
    end
    folder=fileparts(glm_file); if ~exist(folder,'dir'), mkdir(folder); end
    save(glm_file,'G','-v7.3');
end
[matched,order]=ismember(R.subjects,G.subjects);
assert(all(matched) && numel(unique(G.subjects))==numel(G.subjects), ...
    'Expected one GLM record for every PSD participant.');
for band=1:4
    R.features{band}=R.psd(band).power_roi(:,:,2:3);
end
for task=1:2
    R.features{5}(:,:,task)=G.beta(:,order,1,task);
    R.features{6}(:,:,task)=G.beta(:,order,2,task);
end
R.glm_source='Canonical GLM with recorded Unsteady onsets; no extra filter';
end
