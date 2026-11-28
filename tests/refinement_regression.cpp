// 确定性公共 API 精度回归测试；无外部图像或 Python 依赖。
#include "MakeTemplateV1.h"
#include "FindTemplateV1.h"
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>

int main(int argc, char** argv)
{
    if (argc != 2) return 2;
    cv::setNumThreads(1);
    const int factor = 8;
    cv::Mat high(80 * factor, 96 * factor, CV_8U, cv::Scalar(25));
    std::vector<cv::Point> polygon{{12, 18}, {68, 10}, {83, 29}, {63, 42},
                                   {70, 66}, {29, 62}, {13, 44}};
    for (auto& p : polygon) p *= factor;
    cv::fillConvexPoly(high, polygon, cv::Scalar(220), cv::LINE_AA);
    cv::circle(high, cv::Point(39, 31) * factor, 8 * factor, cv::Scalar(25), -1, cv::LINE_AA);
    cv::Mat templ;
    cv::resize(high, templ, cv::Size(96, 80), 0, 0, cv::INTER_AREA);
    auto model = std::make_shared<T_T::Template>();
    SM_V1::CreateTemplate trainer;
    if (!trainer.createTemplate(templ, cv::Mat(templ.size(), CV_8U, cv::Scalar(255)),
                                2, 0, 360, 1.0, false, 20, 60, model) ||
        !trainer.saveModelFile2Json(model, argv[1])) return 3;
    SM_V1::SearchTemplate matcher;
    model = matcher.loadModelFileFromJson(argv[1]);
    if (!model) return 4;
    double totalError[2] = {}, maximumError[2] = {}, totalMs[2] = {};
    const double angles[] = {0.0, 13.4, 37.3, 59.6, 97.2, 143.7, 212.4, 301.6};
    for (int i = 0; i < 8; ++i)
    {
        const double x = 111.2 + (i % 3) * .23, y = 98.3 + (i % 4) * .13;
        // 像素中心在 INTER_AREA 降采样下保持对齐。
        cv::Mat transform = cv::getRotationMatrix2D(
            cv::Point2f(48 * factor + (factor - 1) * .5f,
                        40 * factor + (factor - 1) * .5f), angles[i], 1.0);
        transform.at<double>(0, 2) += (x - 48) * factor;
        transform.at<double>(1, 2) += (y - 40) * factor;
        cv::Mat sceneHigh, scene;
        cv::warpAffine(high, sceneHigh, transform, cv::Size(224 * factor, 200 * factor),
                       cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(25));
        cv::resize(sceneHigh, scene, cv::Size(224, 200), 0, 0, cv::INTER_AREA);
        for (int refined = 0; refined < 2; ++refined)
        {
            T_T::ScaleSearchCfg cfg;
            cfg.subpixel_refine = refined != 0;
            std::vector<T_T::MatchResult> results;
            auto start = std::chrono::steady_clock::now();
            if (!matcher.searchTemplate(scene, cv::Mat(), model, 0, 360, .7f,
                                         1, .5f, 2, 1.0f, false, cfg, results) ||
                results.size() != 1) return 5;
            const double ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - start).count();
            const auto& r = results.front();
            const double error = std::hypot(r.pose.x - x, r.pose.y - y);
            double angleError = std::fmod(std::abs(r.pose.angle - angles[i]), 360.0);
            angleError = std::min(angleError, 360.0 - angleError);
            totalError[refined] += error;
            maximumError[refined] = std::max(maximumError[refined], error);
            totalMs[refined] += ms;
            std::cout << std::setprecision(9) << "CASE " << i << ' ' << refined
                      << " position_error=" << error << " angle_error=" << angleError
                      << " ms=" << ms << '\n';
            if (!std::isfinite(error) || error > 1.5 || angleError > 1.5) return 6;
        }
        if (i == 0)
        {
            // 验证完全可见快捷分支与逐点检查回退分支，
            // 包含极性与梯度阈值；SIMD 结果必须与标量严格一致。
            for (int variant = 0; variant < 7; ++variant)
            {
                cv::Mat input = scene.clone(), mask;
                T_T::ScaleSearchCfg cfg;
                if (variant == 1)
                {
                    mask = cv::Mat(scene.size(), CV_8U, cv::Scalar(255));
                    cv::rectangle(mask, cv::Rect(95, 65, 20, 25), cv::Scalar(0), -1);
                    cfg.min_visible_ratio = .7;
                }
                if (variant == 2)
                {
                    cv::Mat shift = (cv::Mat_<double>(2, 3) << 1, 0, -90, 0, 1, 0);
                    cv::warpAffine(scene, input, shift, scene.size(), cv::INTER_LINEAR,
                                   cv::BORDER_CONSTANT, cv::Scalar(25));
                    cfg.min_visible_ratio = .5;
                }
                if (variant == 3) cfg.min_contrast = 40;
                if (variant == 4 || variant == 5)
                {
                    input = 255 - input;
                    cfg.metric = variant == 4 ? I_I::IGNORE_GLOBAL_POLARITY
                                              : I_I::IGNORE_LOCAL_POLARITY;
                }
                const float greediness = variant == 6 ? .9f : 1.0f;
                std::vector<T_T::MatchResult> scalar, simd;
                if (!matcher.searchTemplate(input, mask, model, 0, 360, .7f, 1, .5f,
                                             2, greediness, false, cfg, scalar)) return 8;
                cfg.use_simd = true;
                if (!matcher.searchTemplate(input, mask, model, 0, 360, .7f, 1, .5f,
                                             2, greediness, false, cfg, simd)) return 8;
                if (scalar.size() != 1 || simd.size() != 1) return 9;
                const auto& a = scalar.front();
                const auto& b = simd.front();
                if (std::hypot(a.pose.x - b.pose.x, a.pose.y - b.pose.y) > 1e-6 ||
                    std::abs(a.pose.angle - b.pose.angle) > 1e-6 ||
                    std::abs(a.score - b.score) > 1e-5 ||
                    std::abs(a.visible_ratio - b.visible_ratio) > 1e-6 ||
                    std::abs(a.matched_ratio - b.matched_ratio) > 1e-6) return 10;
            }
            std::cout << "PASS mask/border/contrast/polarity/SIMD checks\n";
        }
    }
    std::cout << "SUMMARY discrete_mean=" << totalError[0] / 8
              << " refined_mean=" << totalError[1] / 8
              << " refined_max=" << maximumError[1]
              << " discrete_ms=" << totalMs[0] << " refined_ms=" << totalMs[1] << '\n';
    return totalError[1] < totalError[0] ? 0 : 7;
}
