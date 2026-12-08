function [rvv,rhh]  = reflcoeff(locangle,epsilo)
%UNTITLED2 Summary of this function goes here
%   Detailed explanation goes here
   dco = cos(locangle);
   dsi = sin(locangle);
   epco = epsilo.*dco;
   sq = sqrt(epsilo-(dsi).*(dsi));
   rvv=(epco-sq)./(epco+sq);
   rhh=(dco-sq)./(dco+sq);
end
