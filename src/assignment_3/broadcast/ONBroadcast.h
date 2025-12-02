#pragma once
#include <algorithm>
#include <cmath>
#include "AbstractBroadcast.h"

class ONBroadcast final : public AbstractBroadcast {

public:
    using AbstractBroadcast::AbstractBroadcast;

    void execute(std::vector<double> &data) override;
};
