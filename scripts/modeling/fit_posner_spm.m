% fit_posner_spm.m
% Script para ajustar los parámetros del POMDP a los datos empíricos de Posner
% utilizando spm_MDP_VB_X (soporta múltiples factores).

% clear all; clc;

% 1. Cargar Dataset Empírico
disp('Cargando dataset...');
opts = detectImportOptions('/Users/nacho/Library/CloudStorage/OneDrive-UniversidadPontificiaComillas/Lab/00.Modelado/00.posner/00.data/01.preprocessed/posner_clean_dataset.csv');
df = readtable('/Users/nacho/Library/CloudStorage/OneDrive-UniversidadPontificiaComillas/Lab/00.Modelado/00.posner/00.data/01.preprocessed/posner_clean_dataset.csv', opts);

if iscell(df.overt_violation_w1), df.overt_violation_w1 = strcmp(df.overt_violation_w1, 'True'); end
if iscell(df.overt_break_w2), df.overt_break_w2 = strcmp(df.overt_break_w2, 'True'); end
if iscell(df.manual_rt_ms), df.manual_rt_ms = str2double(df.manual_rt_ms); end
if iscell(df.correct), df.correct = strcmp(df.correct, 'True'); end

df = df(~isnan(df.manual_rt_ms), :);
df = df(df.overt_violation_w1 == 0 & df.overt_break_w2 == 0, :);
df = df(df.manual_rt_ms > 150 & df.manual_rt_ms < 1500, :);

subjects = unique(df.subject_id);
N_subj = length(subjects);
fitted_beta = NaN(N_subj, 1);
fitted_zeta = NaN(N_subj, 1);
fitted_omega = NaN(N_subj, 1);
G_all = cell(N_subj, 1);

disp(['Se encontraron ' num2str(N_subj) ' sujetos para modelar (Covert Puro).']);

parfor s = 1:N_subj
    subj = subjects{s};
    subj_data = df(strcmp(df.subject_id, subj), :);
    N_trials = height(subj_data);
    
    if N_trials < 20
        warning(['Sujeto ' subj ' tiene menos de 20 ensayos covert. Saltando...']);
        continue;
    end
    
    disp(['Procesando Sujeto ' num2str(s) '/' num2str(N_subj) ' (' subj ') - ' num2str(N_trials) ' ensayos.']);
    
    mdp_base = build_posner_mdp();
    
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
        if correct, fb_idx = 2; else, fb_idx = 3; end
        
        % IMPORTANTE: Para ajustar la toma de decisiones, el modelo NO puede 
        % "observar" su propia decisión ni el feedback antes de tiempo. Si lo
        % hace, su probabilidad a posteriori de haber elegido la acción es 1.0
        % y el optimizador (Variational Laplace) se queda con gradiente cero.
        % 0 = Observación faltante/desconocida en SPM12.
        % SPM12 spm_MDP_VB_X expects MDP.o to be N_modalities x T (4x3)
        o = zeros(4, 3);
        
        % Modality 1: Cue (Visible en t=1, desaparece t=2 y t=3)
        % IMPORTANTE: Pasar 0 (missing) en lugar de 1, porque A{1}(1,:,:) es 0.
        o(1, :) = [cue_idx, 0, 0];
        
        % Modality 2: Target (Visible en t=2 y t=3, ausente en t=1)
        o(2, :) = [0, target_idx, target_idx];
        
        % Modality 3: Propiocepción Mano 
        % (Visible t=1 y t=2, oculto t=3 para que el optimizador lo prediga)
        o(3, :) = [1, 1, 0];
        
        % Modality 4: Feedback (Oculto t=3 para no hacer trampa)
        o(4, :) = [1, 1, 0];
        
        U_trials{t} = o; 
        
        % Actions taken at t=1 and t=2 for Factor 2
        Y_trials{t} = [1, hand_act]; 
    end
    
    % Preparar el modelo para spm_nlsi_Newton
    M = struct();
    M.L = @(P, M, U, Y) custom_mdp_L(P, M, U, Y);
    
    % Definir los 3 parámetros a estimar con prior 0
    M.pE.beta  = 0; 
    M.pE.zeta  = 0; % spm_Ncdf(0) = 0.5 (Neutral prior)
    M.pE.omega = 0; 
    
    % Varianza de los priors (1/16 restringe para evitar over-fitting extremo)
    M.pC.beta  = 1/16; 
    M.pC.zeta  = 1/16; 
    M.pC.omega = 1/16; 
    
    M.mdp = mdp_base;
    M.nograph = 1; % Disable SPM UI plots to prevent parfor crash
    
    % Inversión Bayesiana Variacional
    try
        [Ep, Cp, F, G] = custom_nlsi_Newton(M, U_trials, Y_trials);
        
        % Guardar trayectoria
        G_all{s} = G;
        
        % Guardar valores transformados (sigmoides)
        sigm = @(x) 1 ./ (1 + exp(-x));
        fitted_beta(s)  = mdp_base.beta * (0.1 + 9.9 * sigm(Ep.beta));
        fitted_zeta(s)  = 0.01 + 0.98 * sigm(Ep.zeta);
        fitted_omega(s) = 0.01 + 0.99 * sigm(Ep.omega);
        
        fprintf('Sujeto %s completado. Beta = %.4f, Zeta = %.4f, Omega = %.4f\n', subj, fitted_beta(s), fitted_zeta(s), fitted_omega(s));
    catch ME
        warning(['Error en inversión para sujeto ' subj ': ' ME.message]);
    end
end

% Guardar resultados en tabla
results_table = table(subjects, fitted_beta, fitted_zeta, fitted_omega, ...
    'VariableNames', {'subject_id', 'EFE_Precision_Beta', 'Cue_Validity_Zeta', 'Learning_Rate_Omega'});

writetable(results_table, '/Users/nacho/Library/CloudStorage/OneDrive-UniversidadPontificiaComillas/Lab/00.Modelado/00.posner/02.results/fitted_parameters.csv');
disp('Parámetros guardados en fitted_parameters.csv');

% --- GUARDAR GRÁFICOS DE DIAGNÓSTICO ---
disp('Generando gráficos de diagnóstico...');
fig_dir = '/Users/nacho/Library/CloudStorage/OneDrive-UniversidadPontificiaComillas/Lab/00.Modelado/00.posner/02.results/diagnostics/';
if ~exist(fig_dir, 'dir'), mkdir(fig_dir); end

for s = 1:N_subj
    if ~isempty(G_all{s})
        fig = figure('Visible', 'off');
        
        % Normalizamos F al valor inicial para ver el incremento (como hace SPM)
        G = G_all{s};
        F0 = G(1);
        bar(G - F0, 'c');
        xlabel('Iteration');
        ylabel('Log-evidence Increase');
        title(sprintf('Free Energy Trajectory (Subj %s)', subjects{s}), 'FontSize', 14);
        grid on; axis square;
        
        saveas(fig, fullfile(fig_dir, sprintf('diag_subject_%s.png', subjects{s})));
        close(fig);
    end
end
disp('Gráficos guardados correctamente.');

% =========================================================================
% FUNCIÓN DEL MODELO GENERATIVO
% ========================================================================= 
function L = custom_mdp_L(P, M, U, Y)
    if ~isstruct(P), P = spm_unvec(P, M.pE); end
    
    mdp = M.mdp;
    
    % --- LA CURA CONTRA EL ACANTILADO ---
    mdp.alpha = 2.0; 
    
    % --- MAPEOS SUAVES (Sin min/max para evitar gradientes cero) ---
    % Función sigmoide logística estándar
    sigm = @(x) 1 ./ (1 + exp(-x));
    
    % 1. BETA (Hyperprior de la Precisión Cognitiva w)
    % Queremos que w varíe entre 0.1 y 10. Por tanto, beta entre 0.1 y 10.
    mdp.beta = mdp.beta * (0.1 + 9.9 * sigm(P.beta));
    
    % 2. ZETA (Validez de la pista)
    % Restringido entre 0.01 y 0.99 para evitar determinismo absoluto
    zeta = 0.01 + 0.98 * sigm(P.zeta);
    mdp.A{1}(:, 1, :) = repmat([0; zeta; 1-zeta], 1, 1, 3);
    mdp.A{1}(:, 2, :) = repmat([0; 1-zeta; zeta], 1, 1, 3);
    
    % Habilitamos el aprendizaje (Dirichlet)
    mdp.a = cell(1, numel(mdp.A));
    for g = 1:numel(mdp.A)
        if g == 1
            mdp.a{g} = mdp.A{g} * 100;
        else
            mdp.a{g} = mdp.A{g} * 1e6;
        end
    end
    
    % 3. OMEGA -> ETA (Tasa de aprendizaje)
    % Restringido entre 0.01 (olvido casi nulo) y 1.0 (actualización rápida)
    mdp.eta = 0.01 + 0.99 * sigm(P.omega);
    
    % Prepare trials
    N_trials = numel(U);
    [MDP(1:N_trials)] = deal(mdp);
    for t = 1:N_trials
        MDP(t).o = U{t};
    end
    
    % Solve MDPs using the multi-factor capable solver
    MDP = spm_MDP_VB_X(MDP);
    
    L = 0;
    for i = 1:N_trials
        for j = 1:numel(Y{i})
            prob = MDP(i).P(1, Y{i}(j), j);
            % --- LA CURA DEFINITIVA (Lapse Rate) ---
            % En lugar de dejar que la probabilidad caiga a 1e-16 (lo que 
            % aplana el gradiente a 0 y engaña a Newton), asumimos que el 
            % humano tiene un 2% de fallos dactilares aleatorios garantizados.
            % Esto acota la probabilidad entre 2% y 98%, manteniendo el 
            % gradiente SIEMPRE curvo y guiando a Newton al valle correcto.
            L = L + log(prob * 0.96 + 0.02);
        end
    end
end
