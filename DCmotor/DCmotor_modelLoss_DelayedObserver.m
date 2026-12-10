function [loss, gradients, physicsLoss, dataLoss] = ...
    DCmotor_modelLoss_DelayedObserver(net, xInput, yData, dt,...
    R, L, J, b, Kt, Ke, U,...
    lambdaPhysics, lambdaData)

    %% Prediction and Derivatives
    x = forward(net, xInput);
    dxdt = (x(:, 2:end) - x(:, 1:end-1)) / dt;
     
    %% Physics loss
    iPred = 0.5 * (x(1, 2:end) + x(1, 1:end-1));
    omegaPred = 0.5 * (x(2, 2:end) + x(2, 1:end-1));
    loadTorquePred = x(3, 2:end);
    uMid = 0.5 * (U(:, 2:end) + U(:, 1:end-1));

    U_scale = max(abs(extractdata(U)));
    M_scale = Kt * max(abs(extractdata(yData(1, :))));
    y_scale = max(abs(extractdata(yData)), [], 2);

    resI = (L * dxdt(1, :) - (uMid - R * iPred - Ke * omegaPred)) / U_scale;
    resOmega = (J * dxdt(2, :) - (Kt * iPred - b * omegaPred - loadTorquePred)) / M_scale;

    physicsLoss = mean(resI.^2 + resOmega.^2);
    
    %% Data loss (2 csatorna: [i; omega], vagy 3 csatorna: [i; omega; loadEq])
    nDataChannels = size(yData, 1);
    dataLoss = mean(((x(1:nDataChannels, :) - yData) ./ y_scale).^2, "all");

    %% Total Loss
    loss = lambdaPhysics * physicsLoss + lambdaData * dataLoss;
    
    %% Gradients
    [gradients] = dlgradient(loss, net.Learnables);
end
