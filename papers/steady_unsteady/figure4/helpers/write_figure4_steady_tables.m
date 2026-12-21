function write_figure4_steady_tables(R, out)
% Use the same task beta in both PSD stages and keep the prior table format.
methods = ["Canonical HRF", "Flexible HRF"];
streams = ["0.083 Hz", "0.125 Hz"];
bands = ["0.01–0.04 Hz", "0.083 Hz", "0.125 Hz", "0.0625–0.25 Hz"];
stages = ["Before HRF regression", "After HRF regression"];
activation = cell(2,1);
coupling = cell(2,1);
for m = 1:2
    [A,B,C] = figure4_uestc_beta_psd(R,1,m);
    A.Stream = reshape(streams(A.Stream),[],1);
    A = addvars(A,repmat(methods(m),height(A),1),'Before',1);
    A.Properties.VariableNames = {'HRF','TaskStream','ROI','nSubjects','MeanBeta', ...
        'Beta_CI95_low','Beta_CI95_high','Cohen_d','OneSample_t','p','q_per_map','df'};
    activation{m} = A;
    D = [B; C];
    D.Stream = reshape(streams(D.Stream),[],1);
    D.Band = reshape(bands(D.Band),[],1);
    stage = repelem(stages',height(B));
    D = addvars(D,repmat(methods(m),height(D),1),stage,'Before',1);
    D.Properties.VariableNames = {'HRF','PSDStage','TaskStream','PSDBand','ROI','nSubjects', ...
        'Pearson_r','CI95_low','CI95_high','p','q_per_map'};
    coupling{m} = D;
end
A = vertcat(activation{:});
B = vertcat(coupling{:});
groups = {'HRF','PSDStage','TaskStream','PSDBand','nSubjects'};
[g, summary] = findgroups(B(:,groups));
[summary.Peak_ROI,summary.Peak_signed_r,summary.Median_abs_r,summary.n_ROI_q_lt_0p05] = ...
    splitapply(@map_summary,B.ROI,B.Pearson_r,B.q_per_map,g);
writetable(A,fullfile(out,'steady_activation_roi_statistics.tsv'),'FileType','text','Delimiter','\t');
writetable(B,fullfile(out,'steady_beta_PSD_correlations.tsv'),'FileType','text','Delimiter','\t');
writetable(summary,fullfile(out,'steady_beta_PSD_map_summary.tsv'),'FileType','text','Delimiter','\t');
end

function [peak_roi,peak_r,median_r,significant] = map_summary(roi,r,q)
[~,peak] = max(abs(r));
peak_roi = roi(peak);
peak_r = r(peak);
median_r = median(abs(r));
significant = nnz(q<.05);
end
