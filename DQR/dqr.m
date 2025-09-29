function [Q, R] = dqr(A)
%DQR  QR decomposition of a dual matrix A = As + Ai*ε (ε^2=0).
%
% Input:
%   A(:,:,1) = As ∈ R^{m×n}  (primal part)
%   A(:,:,2) = Ai ∈ R^{m×n}  (dual   part)
% Output:
%   Q(:,:,1) = Qs ∈ R^{m×m},  Q(:,:,2) = Qi ∈ R^{m×m}
%   R(:,:,1) = Rs ∈ R^{m×n},  R(:,:,2) = Ri ∈ R^{m×n}
% so that:  As + Ai*ε = (Qs + Qi*ε) * (Rs + Ri*ε)
%
% Implements Algorithm 1 (DQR) with full QR to avoid size mismatch.
%
%
%   If you're using this code, please cite the papers:
%   R. Xu, T. Wei, Y. Wei, et al.,
%   "QR decomposition of dual matrices and its application",
%   Applied Mathematics Letters, 2024, 156: 109144.
%
%   R. Xu, T. Wei, Y. Wei, et al.,
%   "QR Decomposition of Dual Matrices and its Application to Traveling
%   Wave Identification in the Brain",
%   arXiv preprint arXiv:2404.13525, 2024.
%
%   Written by Renjie Xu


    % ---- Step 1: full QR of As ----
    [Qs, Rs] = qr(A(:,:,1));           % full QR: Qs is m×m, Rs is m×n
    [m,n]    = size(A(:,:,1));

    % ---- Step 2: rank(Rs) ----
    K = rank(Rs);                      % number of reliable pivots

    % ---- Steps 3–4: init ----
    P = zeros(m, m);
    B = Qs.' * A(:,:,2);               % m×n   (needs full Qs)
    tol = 10*eps(norm(Rs,'fro'));      % small pivot tolerance

    % ---- Steps 5–9: build P column by column ----
    maxCols = min([K, n]);             
    for step = 1 : min(maxCols, m-1)   
        % temp = B(i+1:m,i) - sum_{t=1}^{i-1} Rs(t,i) * P(i+1:m,t)
        temp = B(step+1:m, step);
        if step > 1
            temp = temp - P(step+1:m, 1:step-1) * Rs(1:step-1, step);
        end

        piv = Rs(step, step);
        if abs(piv) < tol
            % P(step+1:m, step) = pinv(piv) * temp;  
            P(step+1:m, step) = 0;
        else
            P(step+1:m, step) = temp / piv;         
        end

        % Skew-symmetrize row part
        P(step, step+1:m) = -P(step+1:m, step).';
    end

    % ---- Steps 10–11: Qi, Ri ----
    Qi = Qs * P;                        % m×m
    Ri = B  - P * Rs;                   % m×n

    % ---- Pack outputs ----
    Q = cat(3, Qs, Qi);
    R = cat(3, Rs, Ri);
end

% function [Q,R] = dqr(A)
% [Q(:,:,1),R(:,:,1)] = qr(A(:,:,1));
% [m,n,~] = size(A);
% P = zeros(m,m);
% 
% %construct P by R(:,:,2) = Q(:,:,1)'*A(:,:,2)-P*R(:,:,1)
% B = Q(:,:,1)'*A(:,:,2);
% iter = min(m-1,n);
% for step = 1:iter
%     temp = B(step+1:end,step);
%     if step > 1
%         for i = 1:step-1
%             temp = temp - R(i,step,1)*P(step+1:end,i);
%         end
%     end
%     P(step+1:end,step) = temp/R(step,step,1);
%     P(step,step+1:end) = -P(step+1:end,step)';
% %     P(2:end,1) = B(2:end,1)/R(1,1,1);
% %     P(3:end,2) = (B(3:end,2)-R(1,2,1)*P(3:end,1))/R(2,2,1);
% %     P(4:end,3) = (B(4:end,3)-R(1,3,1)*P(4:end,1)-R(2,3,1)*P(4:end,2))/R(3,3,1);  
% end
