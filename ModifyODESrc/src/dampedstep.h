#pragma once

/*************************************************************************

Copyright (c) 2023,  Visual Computing and Learning Lab, Peking University

SPDX-License-Identifier: LicenseRef-MITNC-1.0
MIT + NO CLAUDE License (MITNC-1.0). See LICENSE in the repository root.

*************************************************************************/

#ifndef _ODE_DAMPED_STEP_H_
#define _ODE_DAMPED_STEP_H_

#include <ode/common.h>

class dxWorldProcessMemArena;


size_t dxEstimateDamppedStepMemoryRequirements (
    dxBody * const *body, unsigned int nb, dxJoint * const *_joint, unsigned int _nj);

void dInternalDamppedStepIsland (dxWorldProcessMemArena *memarena, dxWorld *world,
    dxBody * const *body, unsigned int nb,
    dxJoint * const *joint, unsigned int nj,
    dReal stepsize);


#endif