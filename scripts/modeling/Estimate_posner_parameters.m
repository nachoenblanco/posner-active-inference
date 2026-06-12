 function [Ep, Cp, F] = Estimate_posner_parameters(DCM)
% Estimate_posner_parameters
% Inverts the Posner POMDP using SPM's Newton-Gauss optimization.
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
    pE.alpha = log(4.0);       % Action precision (positive, lowered to save iterations)
    pE.tau   = log(4.0);       % Time constant for RT (positive)
    
    pC.psi   = 1/2; 
    pC.cue_val = 1/2;
    pC.beta  = 1/2; 
    pC.alpha = 1/2;
    pC.tau   = 1/2;
    
    % 2. Specify model for spm_nlsi_Newton
    % ---------------------------------------------------------------------
    M.L     = @posner_likelihood; 
    M.pE    = pE;
    M.pC    = pC;
    M.hE    = 0;
    M.hC    = 0;
    
    % Pack DCM into U
    U = DCM;
    Y = []; 
    
    % 3. Invert the model
    % ---------------------------------------------------------------------
    % Depending on the SPM version, spm_nlsi_Newton may return 3 or 4 arguments.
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
    Ep.tau   = exp(Ep.tau);
end

function L = posner_likelihood(P, M, U, Y)
% Calculates the log-likelihood of the subject's actions given the parameters P

    DCM = U;
    MDP = DCM.MDP;
    
    % Transform parameters
    psi     = exp(P.psi);
    cue_val = 1 / (1 + exp(-P.cue_val));
    beta  = exp(P.beta);
    alpha = exp(P.alpha);
    tau   = exp(P.tau);
    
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
        MDP(i).tau   = tau;
        
        % 4. Extract empirical action (Transition t2->t3)
        emp_action = MDP(i).u(2, 2); % 2 (Press L) or 3 (Press R)
        MDP(i).u = []; 
        
        % 5. Solve MDP
        mdp_solved = spm_MDP_VB_X(MDP(i));
        
        % 6. Score empirical action
        % SPM12 returns mdp_solved.P as a 3D tensor of Action Marginals: 
        % [1 x Num_Actions x Num_Factors]
        
        % Factor 2 is the Hand. We just extract the probability of the empirical action directly.
        prob = mdp_solved.P(1, emp_action, 2);
        
        % Accumulate log-likelihood of the choice
        L_choice = log(prob * 0.98 + 0.02);
        L = L + L_choice;
        
        % 7. Score Reaction Time (RT)
        if isfield(MDP(i), 'rt') && ~isnan(MDP(i).rt)
            emp_rt_s = MDP(i).rt;
            % Calculate simulated RT from SPM's belief updates
            sim_rt = sum(mdp_solved.rt(:));
            % Map simulated RT to seconds: tau * sim_rt + NDT
            predicted_rt_s = (sim_rt * tau) + 0.150; % NDT = 150ms
            
            % Accumulate log-likelihood of RT (Normal distribution, var = 50ms)
            L_RT = log(normpdf(emp_rt_s, predicted_rt_s, 0.050) + eps);
            L = L + L_RT;
        end
    end
end
