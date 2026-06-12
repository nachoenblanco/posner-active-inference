base_dir = '/Users/nacho/Library/CloudStorage/OneDrive-UniversidadPontificiaComillas/Lab/00.Modelado/00.posner/00.data/';
opts = detectImportOptions([base_dir '01.preprocessed/posner_clean_dataset.csv']);
df = readtable([base_dir '01.preprocessed/posner_clean_dataset.csv'], opts);

if iscell(df.overt_violation_w1), df.overt_violation_w1 = strcmp(df.overt_violation_w1, 'True'); end
if iscell(df.overt_break_w2), df.overt_break_w2 = strcmp(df.overt_break_w2, 'True'); end
if iscell(df.correct), df.correct = strcmp(df.correct, 'True'); end
if iscell(df.manual_rt_ms), df.manual_rt_ms = str2double(df.manual_rt_ms); end

df = df(~isnan(df.manual_rt_ms), :);
df = df(df.overt_violation_w1 == 0 & df.overt_break_w2 == 0 & df.correct == 1, :);

params = readtable([base_dir '03.results/Ridge_reg/posner_covert_parameters.csv']);
params = params(~isnan(params.est_cue_val), :);

for s = 1:height(params)
    subj = params.subject_id{s};
    if isempty(subj), continue; end
    
    subj_data = df(strcmp(df.subject_id, subj), :);
    
    % Valid vs Invalid
    valid_idx = strcmp(subj_data.cue, subj_data.tloc);
    invalid_idx = ~strcmp(subj_data.cue, 'N') & ~strcmp(subj_data.cue, subj_data.tloc);
    
    rt_valid = mean(subj_data.manual_rt_ms(valid_idx));
    rt_invalid = mean(subj_data.manual_rt_ms(invalid_idx));
    posner_effect = rt_invalid - rt_valid;
    
    fprintf('Subj %s: cue_val = %.4f | RT Valid = %.1f, RT Invalid = %.1f | Effect = %.1f ms\n', ...
        subj, params.est_cue_val(s), rt_valid, rt_invalid, posner_effect);
end
