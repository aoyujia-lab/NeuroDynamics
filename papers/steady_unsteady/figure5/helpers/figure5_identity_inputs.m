function identity = figure5_identity_inputs(F, checkpoint)
% Read the HZNU inputs and reuse the identification analysis for those scans.
metadata=dir(fullfile(F.hznu.data_dir,'sub-*','ses-*','roisignals.mat'));
glm_metadata=dir(F.hznu.glm_file);
assert(~isempty(metadata) && isscalar(glm_metadata),'Missing HZNU ROI or HRF input data.');
identity=figure5_checkpoint(checkpoint, ...
    {1,F.hznu,metadata,glm_metadata},@() prepare_identity(F));
end

function data=prepare_identity(F)
[data.result,data.frequency_patterns]=analyse_figure5_identification(F);
end
