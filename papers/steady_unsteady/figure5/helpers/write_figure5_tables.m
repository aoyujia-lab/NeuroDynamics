function write_figure5_tables(R,out)
% Descriptive metrics and out-of-sample predictions; no inferential p values.
if isfield(R,'svm'), write_classification_tables(R,out); end
if isfield(R,'identity'), write_identification_tables(R.identity,out); end
end

function write_classification_tables(R,out)
F=R.settings; rows={}; predictions={};
for band=1:4
    S=R.svm{band};
    rows(end+1,:)={F.band_names{band},S.meta.cvMode,S.metrics.acc, ...
        S.metrics.macro_AUC,S.metrics.AUC(1),S.metrics.AUC(2),S.metrics.AUC(3)};
    for sample=1:numel(S.data.y)
        predictions(end+1,:)={F.band_names{band},R.subjects{S.data.subj_id(sample)}, ...
            F.conditions{S.data.y(sample)},F.conditions{S.cv.y_pred(sample)}, ...
            S.cv.scores(sample,1),S.cv.scores(sample,2),S.cv.scores(sample,3)};
    end
end
write_rows(rows,{'Band','CV','Accuracy','MacroAUC','AUC_Rest','AUC_Steady','AUC_Unsteady'},out,'classification_metrics');
write_rows(predictions,{'Band','Subject','TrueCondition','PredictedCondition','Score_Rest','Score_Steady','Score_Unsteady'}, ...
    out,'classification_predictions');
rows={};
for band=1:4
    f=R.freq(R.ranges{band});
    rows(end+1,:)={F.band_names{band},min(f),max(f),numel(f)};
end
write_rows(rows,{'Band','FirstCenter_Hz','LastCenter_Hz','nBins'},out,'spectral_features');
end

function write_identification_tables(I,out)
writetable(table(I.freq,I.frequency_accuracy,repmat(I.frequency_chance,numel(I.freq),1), ...
    'VariableNames',{'Frequency_Hz','IdentificationAccuracy','Chance'}), ...
    fullfile(out,'HZNU_identification_frequency.tsv'),'FileType','text','Delimiter','\t');
rows={}; correct={}; similarities={}; availability={};
models={I.psd,I.glm}; labels={'PSD','GLM'};
for model=1:2
    M=models{model};
    for reference=1:6
        for query=1:6
            if reference==query, continue; end
            rows(end+1,:)={labels{model},reference,query,M.accuracy(reference,query),M.n(reference,query),M.chance(reference,query)};
            for subject=1:numel(I.subjects)
                correct(end+1,:)={labels{model},I.subjects{subject},reference,query,M.correct(subject,reference,query)};
            end
        end
    end
    for query=1:numel(I.subjects)
        for reference=1:numel(I.subjects)
            similarities(end+1,:)={labels{model},I.subjects{query},I.subjects{reference},M.mean_similarity(query,reference)};
        end
    end
end
for subject=1:numel(I.subjects)
    for run=1:6
        availability(end+1,:)={I.subjects{subject},I.run_names{run},I.scan_lengths(subject,run), ...
            I.has_events(subject,run),I.event_count(subject,run),all(isfinite(I.psd_band(:,subject,run)))};
    end
end
write_rows(rows,{'Feature','ReferenceRun','QueryRun','Accuracy','nMatchedSubjects','Chance'},out,'HZNU_identification_runpairs');
write_rows(correct,{'Feature','Subject','ReferenceRun','QueryRun','Correct'},out,'HZNU_identification_subjects');
write_rows(similarities,{'Feature','QuerySubject','ReferenceSubject','MeanSpatialCorrelation'},out,'HZNU_identification_similarity');
write_rows(availability,{'Subject','Session','nSamples','HasEvents','nEvents','EligibleForIdentification'},out,'HZNU_run_availability');
end

function write_rows(rows,names,out,name)
writetable(cell2table(rows,'VariableNames',names),fullfile(out,[name '.tsv']), ...
    'FileType','text','Delimiter','\t');
end
