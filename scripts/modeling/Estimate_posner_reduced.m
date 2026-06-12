function [Ep, Cp, F] = Estimate_posner_reduced(DCM)
% Estimate_posner_reduced
% Inverts the Posner POMDP using SPM's Newton-Gauss optimization.
% REDUCED MODEL: Does not fit RTs, does not estimate tau.
%
% INPUT:
% DCM.MDP : Array of MDP structures (one per trial) for a single subject
%
% OUTPUT:
% Ep : Estimated parameters (posterior expectations)
% Cp : Posterior covariance
% F  : Free Energy (model evidence)

    % 1. Prior expectations (pE) and prior covariances (pC)
    % ---------------------------------------------------------------------
    pE.psi   = log(1.0);       % IOR decay / Volatility (positive)
    pE.cue_val = log(0.8 / (1 - 0.8)); % Logit transform for 0.8 (bounded 0 to 1)
    pE.beta  = log(1.0);       % EFE precision (positive)
    pE.alpha = log(4.0);       % Action precision (positive)
    
    pC.psi   = 1/2; 
    pC.cue_val = 1/2;
    pC.beta  = 1/2; 
    pC.alpha = 1/2;
    
    % 2. Specify model for spm_nlsi_Newton
    % ---------------------------------------------------------------------
    M.L     = @posner_likelihood_reduced; 
    M.pE    = pE;
    M.pC    = pC;
    M.hE    = 0;
    M.hC    = 0;
    
    % Pack DCM into U
    U = DCM;
    Y = []; 
    
    % 3. Invert the model
    % ---------------------------------------------------------------------
    try
        [Ep, Cp, Eh, F] = spm_nlsi_Newton(M, U, Y);
    catch
        [Ep, Cp, F] = spm_nlsi_Newton(M, U, Y);
    end
    
    % 4. Transform parameters back
    % ---------------------------------------------------------------------
    Ep.psi     = exp(Ep.psi);
    Ep.cue_val = 1 / (1 + exp(-Ep.cue_val)); % spm_invlogit
    Ep.beta  = exp(Ep.beta);
    Ep.alpha = exp(Ep.alpha);
end

function L = posner_likelihood_reduced(P, M, U, Y)
% Calculates the log-likelihood of the subject's actions given the parameters P

    DCM = U;
    MDP = DCM.MDP;
    
    % Transform parameters
    psi     = exp(P.psi);
    cue_val = 1 / (1 + exp(-P.cue_val));
    beta  = exp(P.beta);
    alpha = exp(P.alpha);
    
    p_spat = 0.80; % Base probability of spatial cue vs no cue
    
    L = 0; 
    
    for i = 1:numel(MDP)
        % 1. Re-build A{1} based on cue_val (Cue validity)
        % If F1=1 (Target L)
        MDP(i).A{1}(:, 1, 1) = [1 - p_spat; p_spat * cue_val; p_spat * (1-cue_val)];
        % If F1=2 (Target R)
        MDP(i).A{1}(:, 2, 1) = [1 - p_spat; p_spat * (1-cue_val); p_spat * cue_val];
        
        % 2. Re-build B{1} based on psi (IOR Volatility)
        MDP(i).B{1}(:, :, 1) = spm_softmax(psi * eye(2));
        
        % 3. Set standard precisions
        MDP(i).beta  = beta;
        MDP(i).alpha = alpha;
        
        % 4. Extract empirical action (Transition t2->t3)
        emp_action = MDP(i).u(2, 2); % 2 (Press L) or 3 (Press R)
        MDP(i).u = []; 
        
        % 5. Solve MDP
        mdp_solved = spm_MDP_VB_X(MDP(i));
        
        % 6. Score empirical action
        prob = mdp_solved.P(1, emp_action, 2);
        
        % Accumulate log-likelihood of the choice
        L_choice = log(prob * 0.98 + 0.02);
        L = L + L_choice;
        
        % Note: RT likelihood calculation is REMOVED in this reduced model.
    end
end
