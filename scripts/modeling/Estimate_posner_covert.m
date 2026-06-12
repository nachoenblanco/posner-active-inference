% Estimate_posner_covert.m
% Estimation of ONLY 1 parameter (cue_val) for the complex model (Parallel Version)

addpath(pwd);
%addpath('/Users/nacho/Library/CloudStorage/OneDrive-UniversidadPontificiaComillas/Lab/00.Modelado/00.posner/01.dev/03.modeling');
base_dir = 'C:\Users\iechegoyen\Documents\Nacho\posner_server_pack\00.posner\00.data\';
disp('Cargando dataset...');
opts = detectImportOptions([base_dir '01.preprocessed\posner_clean_dataset.csv']);
df = readtable([base_dir '01.preprocessed\posner_clean_dataset.csv'], opts);

if iscell(df.overt_violation_w1), df.overt_violation_w1 = strcmp(df.overt_violation_w1, 'True'); end
if iscell(df.overt_break_w2), df.overt_break_w2 = strcmp(df.overt_break_w2, 'True'); end
if iscell(df.correct), df.correct = strcmp(df.correct, 'True'); end
if iscell(df.manual_rt_ms), df.manual_rt_ms = str2double(df.manual_rt_ms); end

df = df(~isnan(df.manual_rt_ms), :);
df = df(df.overt_violation_w1 == 0 & df.overt_break_w2 == 0, :);

subjects = unique(df.subject_id);

if exist('DEBUG_MODE', 'var') && DEBUG_MODE
    disp('*** DEBUG MODE ACTIVE: Estimating only the first subject ***');
    subjects = subjects(1);
end

N_subj = length(subjects);
subj_results = cell(N_subj, 1);
cue_val_results = zeros(N_subj, 1);
F_results = zeros(N_subj, 1);

disp(['Procesando ' num2str(N_subj) ' sujetos en paralelo...']);

parfor s = 1:N_subj
    subj = subjects{s};
    subj_data = df(strcmp(df.subject_id, subj), :);
    N_trials = height(subj_data);
    
    if N_trials < 20
        continue;
    end
    
    U_trials = cell(1, N_trials);
    Y_trials = cell(1, N_trials);
    
    for t = 1:N_trials
        cue_str = subj_data.cue{t};
        tloc_str = subj_data.tloc{t};
        correct = subj_data.correct(t);
        
        if strcmp(cue_str, 'L'), cue_idx = 2; elseif strcmp(cue_str, 'R'), cue_idx = 3; else, cue_idx = 1; end
        if strcmp(tloc_str, 'L'), target_idx = 2; else, target_idx = 3; end
        if target_idx == 2
            if correct, hand_act = 2; else, hand_act = 3; end
        else
            if correct, hand_act = 3; else, hand_act = 2; end
        end
        
        % Observaciones (3 modalidades x 3 epochs)
        % 0 = Oculto para que el modelo lo infiera/prediga
        o = zeros(3, 3);
        
        % Modality 1: Cue (Visible t=1)
        o(1, :) = [cue_idx, 0, 0];
        % Modality 2: Target (Visible t=2, t=3)
        o(2, :) = [0, target_idx, target_idx];
        % Modality 3: Feedback (Oculto t=3 para que el optimizador no haga trampa)
        o(3, :) = [1, 1, 0];
        
        U_trials{t} = o; 
        
        % Acciones (3 factores). Factor 3 es Hand Choice.
        % t=1: Start, t=2: Start, t=3: Press
        rt_ms = subj_data.manual_rt_ms(t);
        Y_trials{t} = [1, 1, hand_act, rt_ms]; 
    end
    
    % Preparar el modelo para spm_nlsi_Newton
    M = struct();
    M.L = @(P, M, U, Y) custom_covert_L(P, M, U, Y);
    
    % Prior (Normal distributions around 0)
    M.pE.cue_val  = 0; % spm_Ncdf(0) = 0.5
    M.pC.cue_val  = 1/16; 
    
    M.nograph = 1;
    
    try
        [Ep, Cp, F] = custom_nlsi_Newton(M, U_trials, Y_trials);
        
        sigm = @(x) 1 ./ (1 + exp(-x));
        % Mapeo de cue_val de [0.5 a 0.99]
        est_cue = 0.5 + 0.49 * sigm(Ep.cue_val);
        
        subj_results{s} = subj;
        cue_val_results(s) = est_cue;
        F_results(s) = F(end);
        fprintf('Sujeto %s completado. cue_val = %.4f\n', subj, est_cue);
    catch ME
        subj_results{s} = subj;
        cue_val_results(s) = NaN;
        F_results(s) = NaN;
        warning(['Error en sujeto ' subj ': ' ME.message]);
    end
end

% Filtrar errores
valid = ~isnan(cue_val_results);
subj_valid = subj_results(valid);
cue_valid = cue_val_results(valid);
F_valid = F_results(valid);

T = table(subj_valid, cue_valid, F_valid, 'VariableNames', {'subject_id', 'est_cue_val', 'FreeEnergy'});
writetable(T, [base_dir '03.results\posner_covert_parameters.csv']);
disp('Parallel Estimation of Covert Attention completed!');

% =========================================================================
% FUNCIÓN DE LIKELIHOOD CUSTOM
% ========================================================================= 
function L = custom_covert_L(P, M, U, Y)
    if ~isstruct(P), P = spm_unvec(P, M.pE); end
    
    sigm = @(x) 1 ./ (1 + exp(-x));
    % Limitamos la precision de la pista entre 0.5 (azar) y 0.99 (seguridad extrema)
    cue_val = 0.5 + 0.49 * sigm(P.cue_val);
    
    mdp = build_posner_covert_mdp(cue_val);
    
    N_trials = numel(U);
    [MDP(1:N_trials)] = deal(mdp);
    for t = 1:N_trials
        MDP(t).o = U{t};
    end
    
    % Correr el solver del MDP
    MDP = spm_MDP_VB_X(MDP);
    
    L_choice = 0;
    H = zeros(N_trials, 1);
    RT = zeros(N_trials, 1);
    
    for i = 1:N_trials
        % Asegurar que P es vector columna
        P_pi = MDP(i).P(:);
        
        % Y{i}(3) is the empirical hand_act
        if Y{i}(3) == 2
            prob = P_pi(1) + P_pi(3);
        else
            prob = P_pi(2) + P_pi(4);
        end
        % Absorber errores empíricos (Lapse rate del 2%)
        L_choice = L_choice + log(prob * 0.96 + 0.02);
        
        % Extraer RT
        RT(i) = Y{i}(4);
        
        % Calcular Entropía de la posterior de políticas (Incertidumbre)
        H(i) = -sum(P_pi .* log(P_pi + 1e-16));
    end
    
    % --- Ajuste analítico de RT basado en la entropía (Ryan Smith, 2022) ---
    X = [ones(N_trials, 1), H(:)];
    
    % Usar Ridge Regression (Regularización L2) para evitar explosión de betas
    % cuando la entropía es casi constante (ej. cue_val cerca de 0.5)
    lambda = 1e-4;
    beta = (X' * X + eye(2) * lambda) \ (X' * RT(:));
    
    RT_pred = X * beta;
    
    % Calcular residuos y varianza empírica
    residuals = RT(:) - RT_pred(:);
    SSE = sum(residuals.^2);
    sigma2 = SSE / N_trials;
    
    % Calcular Log-Likelihood de los RTs bajo distribución normal
    L_RT = - (N_trials / 2) * log(2 * pi * sigma2) - (SSE / (2 * sigma2));
    
    % Sumar Likelihood de Decisiones y Likelihood de Tiempos de Reacción
    L = L_choice + L_RT;
end
