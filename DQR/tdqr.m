function [Q, R] = tdqr(A)
%TDQR  Thin QR decomposition of a dual matrix  A = As + Ai * ε  (ε^2 = 0).
%
%   [Q,R] = TDQR(A) assumes As has full column rank (n <= m), and computes
%   the thin QR of As and the first-order dual corrections according to
%   Algorithm 3 (tDQR).
%
%   Input:
%     A(:,:,1) = As ∈ R^{m×n}   (standard/primal part, full column rank)
%     A(:,:,2) = Ai ∈ R^{m×n}   (dual part)
%
%   Output (thin form):
%     Q(:,:,1) = Qs ∈ R^{m×n},   Q(:,:,2) = Qi ∈ R^{m×n}
%     R(:,:,1) = Rs ∈ R^{n×n},   R(:,:,2) = Ri ∈ R^{n×n}
%   so that:  As + Ai*ε = (Qs + Qi*ε) * (Rs + Ri*ε)  up to O(ε).
%
%   Formulae (Algorithm 3):
%     As = Qs * Rs                        (thin QR, Qs orthonormal cols)
%     B  = Qs' * Ai
%     Build P ∈ R^{n×n} by
%        P(2:n,1)   = B(2:n,1) / Rs(1,1),
%        P(i+1:n,i) = ( B(i+1:n,i) - sum_{t=1}^{i-1} Rs(t,i) P(i+1:n,t) ) / Rs(i,i),
%        P(i,i+1:n) = - P(i+1:n,i)^T,   for i = 2..n-1
%     Ri = B - P*Rs
%     Qi = (I - Qs*Qs') * Ai * Rs^{-1} + Qs * P
%
%   Example:
%     m=8; n=4; As = randn(m,n); [U,~] = qr(As,0); As = U*triu(randn(n)); % full col rank
%     Ai = randn(m,n); A = cat(3,As,Ai);
%     [Q,R] = tdqr(A);
%     err_primal = norm(As - Q(:,:,1)*R(:,:,1),'fro')/norm(As,'fro')
%     err_dual   = norm(Ai - (Q(:,:,1)*R(:,:,2)+Q(:,:,2)*R(:,:,1)),'fro')/norm(Ai,'fro')
%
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


    % ------------------------ checks & sizes ------------------------
    [m,n,sz3] = size(A);
    if sz3 ~= 2
        error('tdqr:badInput','A must be m-by-n-by-2 with As=A(:,:,1), Ai=A(:,:,2).');
    end
    if n > m
        error('tdqr:thinQR','Thin QR requires n <= m (full column rank).');
    end

    As = A(:,:,1);
    Ai = A(:,:,2);

    % ------------------------ Step 1: thin QR of As -----------------
    [Qs, Rs] = qr(As, 0);               % Qs: m×n, Rs: n×n (upper)
    piv = abs(diag(Rs));
    tol = 10*eps(norm(Rs,'fro'));
    if any(piv < tol)
        warning('tdqr:pivot','Some diagonal entries of Rs are near-zero (min |diag|=%g).',min(piv));
    end

    % ------------------------ Step 2: init --------------------------
    P = zeros(n, n, 'like', As);        % Algorithm uses n×n P
    B = Qs.' * Ai;                      % n×n

    % ------------------------ Step 4–8: build P ---------------------
    for i = 1 : n-1
        % temp = B(i+1:n,i) - P(i+1:n,1:i-1)*Rs(1:i-1,i)
        temp = B(i+1:n, i);
        if i > 1
            temp = temp - P(i+1:n, 1:i-1) * Rs(1:i-1, i);
        end
        if abs(Rs(i,i)) < tol
            P(i+1:n, i) = 0;
        else
            P(i+1:n, i) = temp / Rs(i,i);      
        end
        P(i, i+1:n) = -P(i+1:n, i).';          % skew fill
    end

    % ------------------------ Step 10: Ri ---------------------------
    Ri = B - P * Rs;                     % n×n

    % ------------------------ Step 9: Qi ----------------------------
    %   Y = Ai / Rs  (solve upper-triangular)
    %   Qi = Y - Qs*(Qs.'*Y) + Qs*P
    Y  = Ai / Rs;                         % m×n，
    Qi = Y - Qs * (Qs.' * Y) + Qs * P;    % m×n

    % ------------------------ pack outputs --------------------------
    Q = cat(3, Qs, Qi);                  % m×n×2
    R = cat(3, Rs, Ri);                  % n×n×2
end

% function [Q,R] = tdqr(A)
% [Q(:,:,1),R(:,:,1)] = qr(A(:,:,1),"econ");
% [m,n,~] = size(A);
% t = min(m,n);
% P = zeros(t,t);
% 
% %construct P by R(:,:,2) = Q(:,:,1)'*A(:,:,2)-P*R(:,:,1)
% B = Q(:,:,1)'*A(:,:,2);
% 
% for step = 1:t-1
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
% 
% %construct R(:,:,2),Q(:,:,2)
% R(:,:,2) = B-P*R(:,:,1);
% Q(:,:,2) = A(:,:,2)/R(:,:,1)+ Q(:,:,1)*(P-B/R(:,:,1));
% 
% end
% 
% %norm(A(:,:,2)-Q(:,:,1)*R(:,:,2)-Q(:,:,2)*R(:,:,1))
