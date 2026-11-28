#include <templatematch/templatematch.h>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <cmath>
#include <iostream>
#include <stdexcept>

int main() {
    cv::Mat tpl(96, 96, CV_8UC1, cv::Scalar(20));
    cv::rectangle(tpl, cv::Rect(22, 26, 50, 38), cv::Scalar(225), -1);
    cv::circle(tpl, cv::Point(38, 42), 8, cv::Scalar(20), -1);

    cv::Mat scene(240, 260, CV_8UC1, cv::Scalar(20));
    cv::Mat rot = cv::getRotationMatrix2D(cv::Point2f(48.f, 48.f), 25.0, 1.0);
    rot.at<double>(0, 2) += 130.0 - 48.0;
    rot.at<double>(1, 2) += 115.0 - 48.0;
    cv::warpAffine(tpl, scene, rot, scene.size(), cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(20));

    tm_create_options co{};
    tm_create_options_default(&co);
    co.angle_start = -180.f;
    co.angle_end = 180.f;
    co.angle_step = 1.f;

    tm_image ti{tpl.data, tpl.cols, tpl.rows, tpl.step};
    tm_model* mdl = nullptr;
    if (tm_model_create(&ti, nullptr, &co, &mdl) != TM_OK || !mdl) {
        std::cerr << "tm_model_create failed: " << tm_last_error() << '\n';
        return 1;
    }

    size_t n_feat = 0;
    int mw = 0, mh = 0;
    if (tm_model_features(mdl, 0, nullptr, 0, &n_feat, &mw, &mh) != TM_OK || n_feat == 0) {
        std::cerr << "tm_model_features failed\n";
        tm_model_free(mdl);
        return 1;
    }

    tm_find_options fo{};
    tm_find_options_default(&fo);
    fo.min_score = 0.65f;
    fo.max_matches = 5;
    fo.subpixel_mode = 1;

    tm_image si{scene.data, scene.cols, scene.rows, scene.step};
    tm_results* res = nullptr;
    if (tm_find(mdl, &si, &fo, &res) != TM_OK || !res || tm_results_count(res) == 0) {
        std::cerr << "tm_find failed: " << tm_last_error() << '\n';
        tm_results_free(res);
        tm_model_free(mdl);
        return 1;
    }

    tm_match m{};
    tm_results_get(res, 0, &m);
    std::cout << "SDK smoke test passed: features=" << n_feat
              << " match=(" << m.x << ", " << m.y << ", angle=" << m.angle_deg
              << ", score=" << m.score << ")\n";
    tm_results_free(res);
    tm_model_free(mdl);
    return 0;
}
