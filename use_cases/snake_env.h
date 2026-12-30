#pragma once
#include <vector>
#include <deque>
#include <random>
#include <cstdint>
#include <array>

static constexpr int GRID_W   = 10;
static constexpr int GRID_H   = 10;
static constexpr int GRID_S = GRID_H * GRID_W;
static constexpr int OBS_DIM  = 23; 
static constexpr int ACT_DIM = 3;
static constexpr int MAT_TOT = (GRID_W + 2) * (GRID_H + 2);
static constexpr int LOOP_THRESHOLD = 10;
static constexpr int RECENT_CAP = 150;  

struct STATE_OBS
{
    // Just change this
    std::array<float, OBS_DIM> grid{};
    std::array<float, MAT_TOT> matrix{};
    std::array<float, MAT_TOT + OBS_DIM> g{};
    const int dim[2] = {GRID_W + 2, GRID_H + 2};
    const int total = grid.size();
    const int gtotal = g.size();
    const int mtotal = matrix.size();
    
    void operator =(const STATE_OBS& other)
    {
        
        grid  = other.grid;
        matrix = other.matrix;
        g = other.g;
        
    }

};

enum class Action : int { STRAIGHT = 0, LEFT = 1, RIGHT = 2 };

struct Point { int x, y; };

struct StepResult
{
    STATE_OBS obs;
    float      reward;
    bool       done;
    int        score;
};

class SnakeEnv {
public:
    SnakeEnv() : rng_(std::random_device{}()) { reset(); }
    Point heading() const { return dir_; }

    void reset()
    {
        snake_.clear();
        int cx = GRID_W / 2, cy = GRID_H / 2;
        snake_.push_back({cx,     cy});
        snake_.push_back({cx - 1, cy});
        snake_.push_back({cx - 2, cy});
        dir_   = {1, 0};
        score_ = 0;
        steps_ = 0;
        snake_size = 3;
        recentHeads_.clear();
        visitCount_.fill(0);
        sinceReset_ = 0;
        spawnFood();
    }
    
    StepResult Obstep(Action a)
    {
        switch (a)
        {
            case Action::LEFT:  dir_ = { dir_.y, -dir_.x }; break;
            case Action::RIGHT: dir_ = {-dir_.y,  dir_.x }; break;
            case Action::STRAIGHT: default: break;
        }

        Point prevHead = snake_.front();
        Point head = { prevHead.x + dir_.x, prevHead.y + dir_.y };
        ++steps_;

        float reward = -0.05f;
        bool  done   = false;

        if (head.x < 0 || head.x >= GRID_W || head.y < 0 || head.y >= GRID_H || isBody(head))
        {
            reward = -10.f;
            done   = true;
            snake_size = 3;
        }
    
        else if (head.x == food_.x && head.y == food_.y)
        {
            float length_bonus = 3.f + (float)snake_.size() / (float)(GRID_W * GRID_H);
            reward = 5.f * length_bonus;
            ++score_;
            snake_.push_front(head);
            spawnFood();
            steps_ = 0;
            snake_size += 1;
            recentHeads_.clear();
            visitCount_.fill(0);
            sinceReset_ = 0;
        }
        else
        {
            // Potential-based shaping: reward closing the distance to food, penalize
            // opening it. With gamma ~= 0.99 this telescopes over the episode to
            // roughly (dist_start - dist_end), so it doesn't change what the optimal
            // policy is — it just gives dense signal instead of relying on the
            // sparse eat-reward alone.
            constexpr float SHAPING_BETA = 1.5f;
            const float maxDist = (float)(GRID_W + GRID_H);
            const float distOld = (float)(std::abs(prevHead.x - food_.x) + std::abs(prevHead.y - food_.y));
            const float distNew = (float)(std::abs(head.x     - food_.x) + std::abs(head.y     - food_.y));
            reward += SHAPING_BETA * (distOld - distNew) / maxDist;
            snake_.push_front(head);
            snake_.pop_back();
        }

        if (!done)
        {
            int hidx = head.y * GRID_W + head.x;
            ++visitCount_[hidx];
            ++sinceReset_;

            if (visitCount_[hidx] > 1)
            {
                float loopPenalty = 0.05f * (float)(visitCount_[hidx] - 1);
                reward -= std::min(loopPenalty, 1.0f);
            }

            recentHeads_.push_back(head);
            if ((int)recentHeads_.size() > RECENT_CAP)
            {
                Point old = recentHeads_.front();
                recentHeads_.pop_front();
                --visitCount_[old.y * GRID_W + old.x];
            }

            if (visitCount_[hidx] >= LOOP_THRESHOLD)
            {
                std::cout << "Looping detected, killing snake \n";
                reward = -10.f;
                done   = true;
                snake_size = 3;
            }
        }

        if (!done && steps_ > GRID_W * GRID_H * 10)
        {
            std::cout << "Took too long \n";
            reward = -10.f;
            done   = true;
        }

        return { getObs(), reward, done, score_ };
    }

    const std::deque<Point>& snake() const { return snake_; }
    Point food()  const { return food_;  }
    int   score() const { return score_; }
 
    STATE_OBS getObs() const
    {
        STATE_OBS o;
        //o.grid = combinedObs();
        //o.matrix = matrixObs();
        o.grid = gridObs(); // Change this also
        return o;
    }

private:
    std::deque<Point> snake_;
    Point             food_{};
    Point             dir_{1, 0};
    int               score_ = 0;
    int               steps_ = 0;
    int               snake_size = 3;
    std::mt19937      rng_;
    std::deque<Point>    recentHeads_;
    std::array<int, GRID_S> visitCount_{};      // how many times each cell was visited "recently"
    int                   sinceReset_ = 0;      // steps since visitCount_ was last decayed/cleared
    bool insideGrid(Point p) const { return ( p.x >= 0 && p.x < GRID_W && p.y >= 0 && p.y < GRID_H);}
        
    bool isBody(Point p) const
    {
        for (auto& s : snake_) if (s.x == p.x && s.y == p.y) return true;
        return false;
    }

    void spawnFood()
    {
        std::uniform_int_distribution<int> dx(0, GRID_W - 1);
        std::uniform_int_distribution<int> dy(0, GRID_H - 1);
        do { food_ = {dx(rng_), dy(rng_)}; } while (isBody(food_));
    }

    float dangerN(int dx, int dy, int N) const
    {
        Point h = snake_.front();
        for (int i = 1; i <= N; ++i)
        {
            int nx = h.x + dx * i;
            int ny = h.y + dy * i;
            if (nx < 0 || nx >= GRID_W || ny < 0 || ny >= GRID_H)
                return 1.f - (float)(i - 1) / N;  
            for (auto& s : snake_)
                if (s.x == nx && s.y == ny)
                    return 1.f - (float)(i - 1) / N;
        }
        return 0.f;
    }

    float bodyDangerN(int dx, int dy, int max_steps) const 
    {
        Point h = snake_.front();
        for (int step = 1; step <= max_steps; ++step) {
            Point p = {h.x + dx * step, h.y + dy * step};
            if (!insideGrid(p)) break;               // stop at wall – not a body danger
            if (isBody(p))  return 1.0f / step;                  // closer body → higher danger
        }
        return 0.0f;
    }
    
    std::array<bool, GRID_S> occupancy() const
    {
        std::array<bool, GRID_S> occ{};
        for (auto& s : snake_) occ[s.y * GRID_W + s.x] = true;
        return occ;
    }

    int floodFillFreeSpace(Point start, const std::array<bool, GRID_S>& occ) const
    {
    if (!insideGrid(start) || occ[start.y * GRID_W + start.x]) return 0;

    std::array<bool, GRID_S>  visited{};
    std::array<Point, GRID_S> stack;
    int sp = 0;
    stack[sp++] = start;
    visited[start.y * GRID_W + start.x] = true;
    int count = 0;

    const int dx[4] = {0, 1, 0, -1};
    const int dy[4] = {-1, 0, 1, 0};

    while (sp > 0)
    {
        Point p = stack[--sp];
        ++count;
        for (int d = 0; d < 4; ++d)
        {
            Point n{p.x + dx[d], p.y + dy[d]};
            if (!insideGrid(n)) continue;
            int ni = n.y * GRID_W + n.x;
            if (visited[ni] || occ[ni]) continue;
            visited[ni] = true;
            stack[sp++] = n;
        }
    }
    return count;
    }
    
    std::array<float, OBS_DIM> gridObs() const 
    {
        std::array<float, OBS_DIM> o{};
        Point h    = snake_.front();
        Point tail = snake_.back();

        o[0] = dangerN( dir_.x,  dir_.y,  4);
        o[1] = dangerN( dir_.y, -dir_.x,  4);
        o[2] = dangerN(-dir_.y,  dir_.x,  4);

        o[3] = (dir_.x ==  0 && dir_.y == -1) ? 1.f : 0.f;
        o[4] = (dir_.x ==  1 && dir_.y ==  0) ? 1.f : 0.f;
        o[5] = (dir_.x ==  0 && dir_.y ==  1) ? 1.f : 0.f;
        o[6] = (dir_.x == -1 && dir_.y ==  0) ? 1.f : 0.f;

        o[7]  = (food_.x < h.x) ? 1.f : 0.f;
        o[8]  = (food_.x > h.x) ? 1.f : 0.f;
        o[9]  = (food_.y < h.y) ? 1.f : 0.f;
        o[10] = (food_.y > h.y) ? 1.f : 0.f;

        o[11] = (food_.x - h.x) / (float)GRID_W;
        o[12] = (food_.y - h.y) / (float)GRID_H;

        o[13] = (float)snake_.size() / (float)(GRID_W * GRID_H);
        o[14] = bodyDangerN( dir_.x,  dir_.y, 4);
        o[15] = bodyDangerN( dir_.y, -dir_.x, 4);
        o[16] = bodyDangerN(-dir_.y,  dir_.x, 4);
        o[17] = ((float)h.y * GRID_W + (float)h.x) / (float)GRID_S;
        o[18] = (float)snake_size / (float)GRID_S;

        auto  occ    = occupancy();
        Point aheadP {h.x + dir_.x, h.y + dir_.y};
        Point leftP  {h.x + dir_.y, h.y - dir_.x};
        Point rightP {h.x - dir_.y, h.y + dir_.x};
        o[19] = floodFillFreeSpace(aheadP, occ) / (float)GRID_S;
        o[20] = floodFillFreeSpace(leftP,  occ) / (float)GRID_S;
        o[21] = floodFillFreeSpace(rightP, occ) / (float)GRID_S;
        o[22] = (std::abs(tail.x - h.x) + std::abs(tail.y - h.y)) / (float)(GRID_W + GRID_H);
        
        


        return o;
    }

    std::array<float, MAT_TOT> matrixObs() const 
    {

        std::array<float, MAT_TOT> o{};
        constexpr int W = GRID_W + 2;  
        constexpr int H = GRID_H + 2; 

        auto idx = [&](int px, int py) { return py * W + px; };
        for (int px = 0; px < W; ++px) 
        {
            o[idx(px, 0)]     = -1.f;   // top row
            o[idx(px, H - 1)] = -1.f;   // bottom row
        }

        for (int py = 0; py < H; ++py) 
        {
            o[idx(0,     py)] = -1.f;   // left col
            o[idx(W - 1, py)] = -1.f;   // right col
        }
        
        o[idx(food_.x + 1, food_.y + 1)] = 5.f;

        const int n = (int)snake_.size();
        for (int i = 0; i < n; ++i)
        {
            const Point& p = snake_[i];
            o[idx(p.x + 1, p.y + 1)] = 1.f / (float)(i + 1);   // head=1.0 ... tail=1/n
        }

        return o;
    }

    std::array<float, MAT_TOT + OBS_DIM> combinedObs() const
    {
        std::array<float, MAT_TOT + OBS_DIM> o{};
        Point h    = snake_.front();
        Point tail = snake_.back();
        constexpr int W = GRID_W + 2;  
        constexpr int H = GRID_H + 2; 

        auto idx = [&](int px, int py) { return py * W + px; };
        for (int px = 0; px < W; ++px) 
        {
            o[idx(px, 0)]     = -1.f;   // top row
            o[idx(px, H - 1)] = -1.f;   // bottom row
        }

        for (int py = 0; py < H; ++py) 
        {
            o[idx(0,     py)] = -1.f;   // left col
            o[idx(W - 1, py)] = -1.f;   // right col
        }
        
        o[idx(food_.x + 1, food_.y + 1)] = 2.f;

        const int n = (int)snake_.size();
        for (int i = 0; i < n; ++i)
        {
            const Point& p = snake_[i];
            o[idx(p.x + 1, p.y + 1)] = (i == 0) ? 1.f :  0.5f;   // head=1.0 ... tail=1/n
        }

        auto  occ    = occupancy();
        Point aheadP {h.x + dir_.x, h.y + dir_.y};
        Point leftP  {h.x + dir_.y, h.y - dir_.x};
        Point rightP {h.x - dir_.y, h.y + dir_.x};

        o[W*H+0] = dangerN( dir_.x,  dir_.y,  4);
        o[W*H+1] = dangerN( dir_.y, -dir_.x,  4);
        o[W*H+2] = dangerN(-dir_.y,  dir_.x,  4);
        o[W*H+3] = (dir_.x ==  0 && dir_.y == -1) ? 1.f : 0.f;
        o[W*H+4] = (dir_.x ==  1 && dir_.y ==  0) ? 1.f : 0.f;
        o[W*H+5] = (dir_.x ==  0 && dir_.y ==  1) ? 1.f : 0.f;
        o[W*H+6] = (dir_.x == -1 && dir_.y ==  0) ? 1.f : 0.f;
        o[W*H+7]  = (food_.x < h.x) ? 1.f : 0.f;
        o[W*H+8]  = (food_.x > h.x) ? 1.f : 0.f;
        o[W*H+9]  = (food_.y < h.y) ? 1.f : 0.f;
        o[W*H+10] = (food_.y > h.y) ? 1.f : 0.f;
        o[W*H+11] = std::abs(food_.x - h.x) / (float)GRID_W;
        o[W*H+12] = std::abs(food_.y - h.y) / (float)GRID_H;
        o[W*H+13] = (float)snake_.size() / (float)(GRID_W * GRID_H);
        o[W*H+14] = bodyDangerN( dir_.x,  dir_.y, 4);
        o[W*H+15] = bodyDangerN( dir_.y, -dir_.x, 4);
        o[W*H+16] = bodyDangerN(-dir_.y,  dir_.x, 4);
        o[W*H+17] = ((float)h.y * GRID_W + (float)h.x) / (float)GRID_S;
        o[W*H+18] = (float)snake_size / (float)GRID_S;
        o[W*H+19] = floodFillFreeSpace(aheadP, occ) / (float)GRID_S;
        o[W*H+20] = floodFillFreeSpace(leftP,  occ) / (float)GRID_S;
        o[W*H+21] = floodFillFreeSpace(rightP, occ) / (float)GRID_S;
        o[W*H+22] = (std::abs(tail.x - h.x) + std::abs(tail.y - h.y)) / (float)(GRID_W + GRID_H);

        return o;
    }

};