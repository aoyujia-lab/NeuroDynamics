function write_figure5_classification_tables(uestc_group, replication_group, rep_subjects, rep_bins, out)
% Export participant-level classification summaries, predictions and ROI counts.
uestc = uestc_group.models;
bands = uestc_group.names;
conditions = uestc_group.conditions;
replication = replication_group.models;
rep_labels = replication_group.names;
rep_conditions = replication_group.conditions;
write_table([confusion_rows(uestc,bands,conditions,'UESTC PSD'); ...
    confusion_rows(replication,rep_labels,rep_conditions,'Replication PSD')],out,'confusion_counts');
bin_table=table(string(rep_labels(:)),cellfun(@min,rep_bins(:)),cellfun(@max,rep_bins(:)), ...
    cellfun(@numel,rep_bins(:)),'VariableNames',{'Feature','FirstCenter_Hz','LastCenter_Hz','nBins'});
write_table(bin_table,out,'replication_frequency_bins');
rows={};
roc=cell(numel(replication),numel(rep_conditions));
for j=1:numel(replication)
    M=replication{j};
    subjects=rep_subjects{j};
    for c=1:numel(rep_conditions)
        [x,y]=perfcurve(M.data.y,M.cv.scores(:,c),c);
        roc{j,c}=table(repmat(string(rep_labels{j}),numel(x),1), ...
            repmat(string(rep_conditions{c}),numel(x),1),x,y, ...
            'VariableNames',{'Feature','Condition','FalsePositiveRate','TruePositiveRate'});
    end
    for sample=1:numel(M.data.y)
        rows(end+1,:)={rep_labels{j},subjects{M.data.subj_id(sample)}, ...
            rep_conditions{M.data.y(sample)},rep_conditions{M.cv.y_pred(sample)},M.cv.scores(sample,1),M.cv.scores(sample,2)};
    end
end
write_table(cell2table(rows,'VariableNames',{'Feature','Subject','TrueCondition','PredictedCondition', ...
    'Score_Rest','Score_Task'}),out,'replication_predictions');
write_table(vertcat(roc{:}),out,'replication_roc');
write_table(classifier_audit([uestc replication],[bands rep_labels]),out,'classification_roi_audit');

end

function T=confusion_rows(models,names,conditions,dataset)
rows={};
for m=1:numel(models)
    counts=confusionmat(models{m}.data.y,models{m}.cv.y_pred,'Order',1:numel(conditions));
    for i=1:numel(conditions)
        for j=1:numel(conditions)
            rows(end+1,:)={dataset,names{m},conditions{i},conditions{j},counts(i,j),counts(i,j)/sum(counts(i,:))};
        end
    end
end
T=cell2table(rows,'VariableNames',{'Dataset','Feature','TrueCondition','PredictedCondition','Count','RowFraction'});
end

function T=classifier_audit(models,names)
counts=zeros(numel(models),2);
for k=1:numel(models)
    used=sum(models{k}.cv.featMask,2);
    counts(k,:)=[models{k}.meta.nROI,min(used)];
end
assert(all(counts(:,1)==counts(:,2)),'The supplement must use all ROIs in every fold.');
T=table(string(names(:)),counts(:,1),counts(:,2), ...
    'VariableNames',{'Feature','AvailableROIs','MinimumROIsUsedPerFold'});
end

function write_table(T,out,stem)
writetable(T,fullfile(out,[stem '.tsv']),'FileType','text','Delimiter','\t');
end
